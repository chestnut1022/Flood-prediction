import os
import re
import json
import pickle
import argparse
from typing import Tuple, List, Dict, Any, Optional

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

def h5_compression_kwargs(compression: Optional[str], compression_opts: Optional[int] = None) -> dict:
    if compression is None or compression == "none":
        return {}
    if compression == "gzip":
        return {"compression": "gzip", "compression_opts": compression_opts}
    if compression == "lzf":
        return {"compression": "lzf"}
    raise ValueError(f"不支持的 compression: {compression}")


class ASCReader:
    @staticmethod
    def read_asc(file_path: str) -> Tuple[np.ndarray, dict]:
        header = {}
        with open(file_path, "r") as f:
            for _ in range(6):
                line = f.readline().strip().split()
                if len(line) == 2:
                    key, value = line[0].lower(), line[1]
                    try:
                        header[key] = float(value) if "." in value else int(value)
                    except ValueError:
                        header[key] = value

            data = []
            for line in f:
                row = [float(x) for x in line.strip().split()]
                if row:
                    data.append(row)

        data = np.asarray(data, dtype=np.float32)
        nodata_value = header.get("nodata_value", -9999)
        data[data == nodata_value] = np.nan
        return data, header


def check_same_grid(reference_header: dict, other_header: dict, name: str):
    keys = ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize"]
    for k in keys:
        if k in reference_header and k in other_header:
            if abs(float(reference_header[k]) - float(other_header[k])) > 1e-6:
                raise ValueError(
                    f"{name} 与 DEM 网格不一致: {k}, "
                    f"DEM={reference_header[k]}, {name}={other_header[k]}"
                )

def build_flood_target(flood_raw: np.ndarray, min_flood_depth: float) -> np.ndarray:
    flood_target = flood_raw.copy()
    nan_mask = np.isnan(flood_target)
    valid_mask = ~nan_mask
    flood_target[valid_mask & (flood_target <= min_flood_depth)] = 0.0
    flood_target[nan_mask] = np.nan
    return flood_target.astype(np.float32)


def build_target_valid_mask(flood_raw: np.ndarray) -> np.ndarray:
    return (~np.isnan(flood_raw)).astype(bool)


def transform_and_normalize_flood_target(flood_target: np.ndarray, norm_stats: dict) -> np.ndarray:
    transform = norm_stats.get("flood_transform", "linear")

    flood_proc = flood_target.astype(np.float32).copy()
    flood_proc = np.where(np.isnan(flood_proc), np.nan, np.maximum(flood_proc, 0.0))

    if transform == "log1p":
        flood_proc = np.log1p(flood_proc)
        target_min = float(norm_stats["target_min"])
        target_max = float(norm_stats["target_max"])
    elif transform == "linear":
        target_min = float(norm_stats["flood_min"])
        target_max = float(norm_stats["flood_max"])
    else:
        raise ValueError(f"Unsupported flood_transform: {transform}")

    flood_norm = (flood_proc - target_min) / (target_max - target_min + 1e-8)
    flood_norm = np.nan_to_num(flood_norm, nan=0.0, posinf=1.0, neginf=0.0)
    flood_norm = np.clip(flood_norm, 0.0, 1.0)
    return flood_norm.astype(np.float32)


def inverse_transform_flood_target(flood_norm: np.ndarray, norm_stats: dict) -> np.ndarray:
    transform = norm_stats.get("flood_transform", "linear")
    pred = np.asarray(flood_norm, dtype=np.float32)
    pred = np.clip(pred, 0.0, 1.0)

    if transform == "log1p":
        target_min = float(norm_stats["target_min"])
        target_max = float(norm_stats["target_max"])
        pred_log = pred * (target_max - target_min) + target_min
        depth = np.expm1(pred_log)
    elif transform == "linear":
        flood_min = float(norm_stats["flood_min"])
        flood_max = float(norm_stats["flood_max"])
        depth = pred * (flood_max - flood_min) + flood_min
    else:
        raise ValueError(f"Unsupported flood_transform: {transform}")

    return np.maximum(depth, 0.0).astype(np.float32)

def load_window_config(config_file: str) -> dict:
    with open(config_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "events" not in data or not isinstance(data["events"], dict):
        raise ValueError(f"窗口 JSON 缺少 events 字段或格式错误: {config_file}")
    return data


def infer_time_settings_from_window_config(window_config: dict) -> Dict[str, int]:
    params = window_config.get("parameters", {}) or {}
    compat = params.get("compatible_preprocessing_args", {}) or {}

    def get_first_event() -> dict:
        events = window_config.get("events", {})
        if not events:
            raise ValueError("窗口 JSON 中 events 为空。")
        first_key = sorted(events.keys(), key=lambda x: int(str(x).split("_")[-1]) if "_" in str(x) else str(x))[0]
        return events[first_key]

    first_event = get_first_event()

    expected_seq_len = (
        compat.get("expected_seq_len")
        or params.get("expected_seq_len")
        or params.get("sequence_length")
        or first_event.get("sequence_length")
        or len(first_event.get("rainfall_files", []))
    )
    warmup_steps = (
        compat.get("warmup_steps")
        or params.get("warmup_steps")
        or params.get("warmup_hours")
        or first_event.get("warmup_hours")
        or 0
    )
    main_start_step = (
        compat.get("main_start_step")
        or params.get("main_start_step")
        or first_event.get("main_start_step_in_sequence")
        or int(warmup_steps) + 1
    )
    main_end_step = (
        compat.get("main_end_step")
        or params.get("main_end_step")
        or first_event.get("main_end_step_in_sequence")
        or int(expected_seq_len)
    )

    out = {
        "expected_seq_len": int(expected_seq_len),
        "warmup_steps": int(warmup_steps),
        "main_start_step": int(main_start_step),
        "main_end_step": int(main_end_step),
    }
    return out


def load_event_split(
    split_csv_path: str,
    window_config: Optional[dict] = None,
) -> Tuple[List[int], List[int], List[int]]:
    if not os.path.exists(split_csv_path):
        raise FileNotFoundError(f"事件划分文件不存在: {split_csv_path}")

    df = pd.read_csv(split_csv_path, encoding="utf-8-sig")
    if "event_id" not in df.columns:
        raise ValueError(
            f"事件划分文件缺少 event_id 字段，当前字段为: {list(df.columns)}"
        )

    if "dataset_split" in df.columns:
        split_col = "dataset_split"
    elif "subset" in df.columns:
        split_col = "subset"
        print("警告: 当前划分表使用旧字段 subset，建议统一改为 dataset_split。")
    else:
        raise ValueError(
            "事件划分文件必须包含 dataset_split 或 subset 字段，"
            f"当前字段为: {list(df.columns)}"
        )

    df = df.copy()
    df["event_id"] = pd.to_numeric(df["event_id"], errors="raise").astype(int)
    if (df["event_id"] <= 0).any():
        bad = df.loc[df["event_id"] <= 0, "event_id"].tolist()
        raise ValueError(f"event_id 必须为正整数，发现非法值: {bad}")

    df[split_col] = (
        df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({
            "training": "train",
            "validation": "val",
            "valid": "val",
            "testing": "test",
        })
    )

    allowed = {"train", "val", "test"}
    invalid_labels = sorted(set(df[split_col].tolist()) - allowed)
    if invalid_labels:
        raise ValueError(
            f"事件划分表存在非法标签: {invalid_labels}；仅允许 train、val、test。"
        )

    duplicated = df.loc[
        df["event_id"].duplicated(keep=False),
        ["event_id", split_col],
    ].sort_values("event_id")
    if not duplicated.empty:
        raise ValueError(
            "同一事件在划分表中重复出现:\n"
            f"{duplicated.to_string(index=False)}"
        )

    train_events = sorted(df.loc[df[split_col] == "train", "event_id"].tolist())
    val_events = sorted(df.loc[df[split_col] == "val", "event_id"].tolist())
    test_events = sorted(df.loc[df[split_col] == "test", "event_id"].tolist())

    if not train_events or not val_events or not test_events:
        raise ValueError(
            "train、val、test 至少有一个为空，请检查事件划分文件。"
        )

    train_set = set(train_events)
    val_set = set(val_events)
    test_set = set(test_events)
    overlap_tv = train_set & val_set
    overlap_tt = train_set & test_set
    overlap_vt = val_set & test_set
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "事件划分不互斥："
            f"train∩val={sorted(overlap_tv)}, "
            f"train∩test={sorted(overlap_tt)}, "
            f"val∩test={sorted(overlap_vt)}"
        )

    if window_config is not None:
        config_events = window_config.get("events", {})
        if not config_events:
            raise ValueError("窗口 JSON 中 events 为空。")

        config_event_ids = set()
        for event_key in config_events.keys():
            match = re.fullmatch(r"Event_(\d+)", str(event_key))
            if match is None:
                raise ValueError(f"窗口 JSON 中存在非法事件键: {event_key!r}")
            config_event_ids.add(int(match.group(1)))

        split_event_ids = train_set | val_set | test_set
        missing_in_config = sorted(split_event_ids - config_event_ids)
        missing_in_split = sorted(config_event_ids - split_event_ids)

        if missing_in_config:
            raise ValueError(
                "划分 CSV 中的以下事件不在窗口 JSON 中: "
                f"{missing_in_config}。请使用包含全部事件的 warmX_windows.json。"
            )
        if missing_in_split:
            raise ValueError(
                "窗口 JSON 中的以下事件未出现在划分 CSV 中: "
                f"{missing_in_split}。正式实验不允许事件未分配。"
            )

        split_lookup = {
            int(row["event_id"]): str(row[split_col])
            for _, row in df.iterrows()
        }
        mismatch_rows = []
        for event_key, event_info in config_events.items():
            event_id = int(str(event_key).split("_")[-1])
            json_split = event_info.get("dataset_split")
            if json_split is None:
                continue
            json_split = str(json_split).strip().lower()
            csv_split = split_lookup[event_id]
            if json_split != csv_split:
                mismatch_rows.append({
                    "event_id": event_id,
                    "json_split": json_split,
                    "csv_split": csv_split,
                })

        if mismatch_rows:
            mismatch_df = pd.DataFrame(mismatch_rows).sort_values("event_id")
            raise ValueError(
                "窗口 JSON 与事件划分 CSV 的 dataset_split 标记不一致:\n"
                f"{mismatch_df.to_string(index=False)}"
            )

    print("\n事件级数据划分检查通过:")
    print(f"  Train: {len(train_events)} events")
    print(f"  Val  : {len(val_events)} events")
    print(f"  Test : {len(test_events)} events")
    print(f"  Total: {len(train_events) + len(val_events) + len(test_events)} events")

    return train_events, val_events, test_events

def preprocess_static_asc_to_array(
    asc_path: str,
    name: str,
    use_log1p: bool = False,
    clip_min_percentile: float = None,
    clip_max_percentile: float = None,
    force_nonnegative: bool = False,
):
    data, header = ASCReader.read_asc(asc_path)

    nan_mask = np.isnan(data)
    valid = data[~nan_mask]
    if valid.size == 0:
        raise ValueError(f"{name} 全部为 NaN，无法归一化: {asc_path}")

    data_proc = data.copy()

    if force_nonnegative:
        data_proc = np.where(np.isnan(data_proc), np.nan, np.maximum(data_proc, 0.0))

    valid_proc_raw = data_proc[~np.isnan(data_proc)]

    if clip_min_percentile is not None:
        p_min = np.nanpercentile(valid_proc_raw, clip_min_percentile)
        data_proc = np.where(np.isnan(data_proc), np.nan, np.maximum(data_proc, p_min))

    if clip_max_percentile is not None:
        p_max = np.nanpercentile(valid_proc_raw, clip_max_percentile)
        data_proc = np.where(np.isnan(data_proc), np.nan, np.minimum(data_proc, p_max))

    if use_log1p:
        valid_after_clip = data_proc[~np.isnan(data_proc)]
        if np.nanmin(valid_after_clip) < 0:
            print(f"警告: {name} 存在负值，将先裁剪到 0 后再 log1p。")
            data_proc = np.where(np.isnan(data_proc), np.nan, np.maximum(data_proc, 0.0))
        data_proc = np.log1p(data_proc)

    valid_proc = data_proc[~np.isnan(data_proc)]
    data_min = float(np.nanmin(valid_proc))
    data_max = float(np.nanmax(valid_proc))

    if data_max - data_min < 1e-8:
        raise ValueError(f"{name} 最大值和最小值相同，无法归一化: {asc_path}")

    data_norm = (data_proc - data_min) / (data_max - data_min + 1e-8)
    data_norm = np.nan_to_num(data_norm, nan=0.0, posinf=1.0, neginf=0.0)
    data_norm = np.clip(data_norm, 0.0, 1.0)

    print(f"\n{name} 读取完成: {asc_path}")
    print(f"{name} shape: {data.shape}")
    print(f"{name} NaN 占比: {nan_mask.mean():.4f}")
    print(f"{name} 归一化范围: [{data_min:.6f}, {data_max:.6f}]" + ("，已使用 log1p" if use_log1p else ""))

    if clip_min_percentile is not None or clip_max_percentile is not None:
        print(f"{name} 百分位裁剪: min_p={clip_min_percentile}, max_p={clip_max_percentile}")

    return data_norm.astype(np.float32), header, data_min, data_max, nan_mask.astype(bool)


def preprocess_topographic_inputs(
    dem_asc_path: str,
    hand_asc_path: str,
    flow_acc_asc_path: str,
    flow_acc_clip_max_percentile: float = 99.5,
    hand_clip_max_percentile: float = 99.5,
):
    dem, dem_header, dem_min, dem_max, dem_nan_mask = preprocess_static_asc_to_array(
        dem_asc_path, name="DEM", use_log1p=False, force_nonnegative=False
    )

    hand, hand_header, hand_min, hand_max, hand_nan_mask = preprocess_static_asc_to_array(
        hand_asc_path,
        name="HAND",
        use_log1p=False,
        force_nonnegative=True,
        clip_min_percentile=None,
        clip_max_percentile=hand_clip_max_percentile,
    )

    flow_acc, flow_header, flow_acc_min, flow_acc_max, flow_acc_nan_mask = preprocess_static_asc_to_array(
        flow_acc_asc_path,
        name="flow_acc",
        use_log1p=True,
        force_nonnegative=True,
        clip_min_percentile=None,
        clip_max_percentile=flow_acc_clip_max_percentile,
    )

    if hand.shape != dem.shape:
        raise ValueError(f"HAND 尺寸与 DEM 不一致: HAND={hand.shape}, DEM={dem.shape}")
    if flow_acc.shape != dem.shape:
        raise ValueError(f"flow_acc 尺寸与 DEM 不一致: flow_acc={flow_acc.shape}, DEM={dem.shape}")

    check_same_grid(dem_header, hand_header, "HAND")
    check_same_grid(dem_header, flow_header, "flow_acc")

    static_valid_mask = (~dem_nan_mask) & (~hand_nan_mask) & (~flow_acc_nan_mask)

    topo = {
        "dem": dem,
        "hand": hand,
        "flow_acc": flow_acc,
        "dem_nan_mask": dem_nan_mask,
        "hand_nan_mask": hand_nan_mask,
        "flow_acc_nan_mask": flow_acc_nan_mask,
        "static_valid_mask": static_valid_mask.astype(bool),
    }

    topo_stats = {
        "dem_min": dem_min,
        "dem_max": dem_max,
        "hand_min": hand_min,
        "hand_max": hand_max,
        "hand_clip_max_percentile": hand_clip_max_percentile,
        "flow_acc_min_log1p": flow_acc_min,
        "flow_acc_max_log1p": flow_acc_max,
        "flow_acc_clip_max_percentile": flow_acc_clip_max_percentile,
        "flow_acc_use_log1p": True,
    }

    print("\n静态水文地形因子预处理完成。")
    print(f"DEM 有效像元占比      : {(~dem_nan_mask).mean():.4f}")
    print(f"HAND 有效像元占比     : {(~hand_nan_mask).mean():.4f}")
    print(f"flow_acc 有效像元占比 : {(~flow_acc_nan_mask).mean():.4f}")
    print(f"综合 static_valid_mask 有效像元占比: {static_valid_mask.mean():.4f}")

    return topo, topo_stats

def infer_time_index_from_filename(file_name: str) -> int:
    base = os.path.basename(file_name)
    nums = re.findall(r"\d+", base)
    if len(nums) == 0:
        raise ValueError(f"无法从文件名中解析时间编号: {file_name}")
    return int(nums[-1])


def get_time_info(event_info: Dict[str, Any], t: int, rainfall_file: str, flood_file: str):
    time_mappings = event_info.get("time_mappings", None)

    if time_mappings is not None and len(time_mappings) > t:
        mapping = time_mappings[t]
        time_index = (
            mapping.get("time_index")
            or mapping.get("absolute_time_index")
            or mapping.get("rainfall_index")
            or infer_time_index_from_filename(flood_file)
        )
        window_relative_index = mapping.get("window_relative_index", mapping.get("sequence_position", t + 1))
        sequence_position = mapping.get("sequence_position", t + 1)
        is_core_window = bool(mapping.get("is_core_window", mapping.get("is_main_eval", True)))
        is_pre_context = bool(mapping.get("is_pre_context", False))
        is_post_context = bool(mapping.get("is_post_context", False))
        timestamp = str(mapping.get("timestamp", ""))
    else:
        time_index = infer_time_index_from_filename(flood_file)
        window_relative_index = t + 1
        sequence_position = t + 1
        is_core_window = True
        is_pre_context = False
        is_post_context = False
        timestamp = ""

    return {
        "time_index": int(time_index),
        "window_relative_index": int(window_relative_index),
        "sequence_position": int(sequence_position),
        "is_core_window": bool(is_core_window),
        "is_pre_context": bool(is_pre_context),
        "is_post_context": bool(is_post_context),
        "timestamp": timestamp,
    }


def build_event_sequence_items(event_info: Dict[str, Any]) -> List[Dict[str, Any]]:

    rainfall_files = event_info["rainfall_files"]
    flood_files = event_info["flood_files"]

    if len(rainfall_files) != len(flood_files):
        raise ValueError(f"rainfall_files 与 flood_files 数量不一致: {len(rainfall_files)} vs {len(flood_files)}")

    items = []
    for t, (rain_file, flood_file) in enumerate(zip(rainfall_files, flood_files)):
        info = get_time_info(event_info, t, rain_file, flood_file)
        items.append({
            "source_index": int(t),
            "rainfall_file": rain_file,
            "flood_file": flood_file,
            **info,
        })

    items = sorted(items, key=lambda x: (x["sequence_position"], x["source_index"]))
    for i, item in enumerate(items):
        item["sequence_position"] = int(i + 1)
        item["window_relative_index"] = int(i + 1)

    return items


def make_time_masks(max_seq_len: int, actual_seq_len: int, warmup_steps: int, main_start_step: int, main_end_step: int):
    positions = np.arange(1, max_seq_len + 1, dtype=np.int32)
    sequence_valid = positions <= int(actual_seq_len)
    warmup_time_mask = sequence_valid & (positions <= int(warmup_steps))
    main_eval_time_mask = sequence_valid & (positions >= int(main_start_step)) & (positions <= int(main_end_step))
    loss_time_weight = main_eval_time_mask.astype(np.float32)
    return (
        sequence_valid.astype(bool),
        warmup_time_mask.astype(bool),
        main_eval_time_mask.astype(bool),
        loss_time_weight.astype(np.float32),
    )


def validate_time_masks_against_json(event_info: Dict[str, Any], max_seq_len: int, warmup_steps: int, main_start_step: int, main_end_step: int):
    items = build_event_sequence_items(event_info)
    if len(items) != max_seq_len:
        return
    for item in items:
        pos = int(item["sequence_position"])
        expected_pre = pos <= warmup_steps
        expected_main = main_start_step <= pos <= main_end_step
        if bool(item["is_pre_context"]) != expected_pre:
            raise ValueError(
                f"JSON 时间标记与 warmup_steps 不一致: pos={pos}, "
                f"is_pre_context={item['is_pre_context']}, expected={expected_pre}"
            )
        if bool(item["is_core_window"]) != expected_main:
            raise ValueError(
                f"JSON 时间标记与 main_start/end 不一致: pos={pos}, "
                f"is_core_window={item['is_core_window']}, expected={expected_main}"
            )

def compute_global_region_mask(
    rainfall_base_dir: str,
    event_id: int,
    window_config: dict,
    static_valid_mask: np.ndarray = None,
    rainfall_subdir: str = "rainfall",
) -> np.ndarray:
    event_key = f"Event_{event_id}"
    if event_key not in window_config["events"]:
        raise ValueError(f"{event_key} 不在窗口配置中")

    event_info = window_config["events"][event_key]
    seq_items = build_event_sequence_items(event_info)
    if len(seq_items) == 0:
        raise ValueError(f"{event_key} 没有可用时间步，无法构造 region_mask")

    first_rain_file = seq_items[0]["rainfall_file"]
    rain_path = os.path.join(rainfall_base_dir, event_key, rainfall_subdir, first_rain_file)
    if not os.path.exists(rain_path):
        raise FileNotFoundError(f"无法找到研究区域参考降雨文件: {rain_path}")

    rain_data, _ = ASCReader.read_asc(rain_path)
    rain_valid_mask = ~np.isnan(rain_data)

    if static_valid_mask is not None:
        if static_valid_mask.shape != rain_valid_mask.shape:
            raise ValueError(f"static_valid_mask 与 rain_valid_mask 尺寸不一致: {static_valid_mask.shape} vs {rain_valid_mask.shape}")
        region_mask = rain_valid_mask & static_valid_mask.astype(bool)
    else:
        region_mask = rain_valid_mask

    print(f"全局 region_mask 构建完成，有效像元占比: {region_mask.mean():.4f}")
    return region_mask.astype(bool)

def validate_normalization_stats(
    norm_stats: dict,
    expected_flood_log1p: bool,
    min_flood_depth: float,
    expected_train_events: Optional[List[int]] = None,
) -> dict:
    required = {
        "rain_min", "rain_max",
        "flood_min", "flood_max",
        "flood_transform", "target_min", "target_max",
    }
    missing = required - set(norm_stats.keys())
    if missing:
        raise ValueError(f"归一化参数缺少字段: {sorted(missing)}")

    checked = dict(norm_stats)
    for key in ["rain_min", "rain_max", "flood_min", "flood_max", "target_min", "target_max"]:
        value = float(checked[key])
        if not np.isfinite(value):
            raise ValueError(f"归一化参数 {key} 不是有限数值: {value}")
        checked[key] = value

    if checked["rain_max"] <= checked["rain_min"]:
        raise ValueError(
            f"rain_max 必须大于 rain_min，当前为 "
            f"{checked['rain_max']} <= {checked['rain_min']}"
        )
    if checked["flood_max"] <= 0:
        raise ValueError(f"flood_max 必须 > 0，当前为 {checked['flood_max']}")
    if checked["target_max"] <= checked["target_min"]:
        raise ValueError(
            f"target_max 必须大于 target_min，当前为 "
            f"{checked['target_max']} <= {checked['target_min']}"
        )

    expected_transform = "log1p" if expected_flood_log1p else "linear"
    actual_transform = str(checked["flood_transform"]).strip().lower()
    if actual_transform != expected_transform:
        raise ValueError(
            "公共归一化参数与当前 target 变换不一致："
            f"参数文件={actual_transform}, 当前命令={expected_transform}。"
        )
    checked["flood_transform"] = actual_transform
    checked["target_is_log1p"] = bool(actual_transform == "log1p")

    stored_threshold = checked.get("min_flood_depth")
    if stored_threshold is not None and not np.isclose(
        float(stored_threshold), float(min_flood_depth), rtol=0.0, atol=1e-12
    ):
        raise ValueError(
            "公共归一化参数使用的 min_flood_depth 与当前设置不一致："
            f"参数文件={stored_threshold}, 当前={min_flood_depth}。"
        )

    if expected_train_events is not None and checked.get("source_train_event_ids") is not None:
        source_events = sorted(int(x) for x in checked["source_train_event_ids"])
        expected_events = sorted(int(x) for x in expected_train_events)
        if source_events != expected_events:
            raise ValueError(
                "公共归一化参数对应的训练事件与当前划分不一致：\n"
                f"参数文件训练事件={source_events}\n"
                f"当前训练事件={expected_events}"
            )

    return checked


def compute_min_max_from_events(
    rainfall_base_dir: str,
    flood_base_dir: str,
    train_events: List[int],
    window_config: dict,
    min_flood_depth: float,
    flood_log1p: bool = True,
    rainfall_subdir: str = "rainfall",
    flood_subdir: str = "result",
) -> dict:

    if not train_events:
        raise ValueError("train_events 为空，无法计算归一化参数。")

    rain_min = np.inf
    rain_max = -np.inf
    flood_max = -np.inf
    processed_steps = 0

    print("正在严格计算训练集归一化参数...")

    for e in tqdm(train_events, desc="计算归一化参数"):
        event_key = f"Event_{e}"
        if event_key not in window_config["events"]:
            raise ValueError(
                f"训练事件 {event_key} 不在窗口配置中。"
                "请使用包含全部事件的窗口 JSON。"
            )

        try:
            seq_items = build_event_sequence_items(window_config["events"][event_key])
        except Exception as ex:
            raise RuntimeError(
                f"训练事件 {event_key} 无法构造完整序列: {ex}"
            ) from ex

        if not seq_items:
            raise ValueError(f"训练事件 {event_key} 的序列为空。")

        rain_dir = os.path.join(rainfall_base_dir, event_key, rainfall_subdir)
        flood_dir = os.path.join(flood_base_dir, event_key, flood_subdir)

        for item in seq_items:
            rain_path = os.path.join(rain_dir, item["rainfall_file"])
            flood_path = os.path.join(flood_dir, item["flood_file"])

            if not os.path.exists(rain_path):
                raise FileNotFoundError(
                    f"计算归一化参数时缺少降雨 ASC: {rain_path}"
                )
            if not os.path.exists(flood_path):
                raise FileNotFoundError(
                    f"计算归一化参数时缺少洪水 ASC: {flood_path}"
                )

            r, _ = ASCReader.read_asc(rain_path)
            f_raw, _ = ASCReader.read_asc(flood_path)
            if r.shape != f_raw.shape:
                raise ValueError(
                    f"{event_key} 时间步 {item['sequence_position']} 的降雨与洪水尺寸不一致: "
                    f"rain={r.shape}, flood={f_raw.shape}"
                )

            f_target = build_flood_target(f_raw, min_flood_depth)
            r_valid = r[np.isfinite(r)]
            f_valid = f_target[np.isfinite(f_target)]

            if r_valid.size == 0:
                raise ValueError(f"降雨 ASC 无有效像元: {rain_path}")
            if f_valid.size == 0:
                raise ValueError(f"洪水 ASC 无有效像元: {flood_path}")

            rain_min = min(rain_min, float(r_valid.min()))
            rain_max = max(rain_max, float(r_valid.max()))
            flood_max = max(flood_max, float(f_valid.max()))
            processed_steps += 1

    if processed_steps == 0:
        raise ValueError("没有成功读取任何训练时间步，无法计算归一化参数。")
    if not np.isfinite(rain_min) or not np.isfinite(rain_max):
        raise ValueError("训练集降雨归一化范围不是有限值。")
    if rain_max <= rain_min:
        raise ValueError(
            f"训练集 rain_max <= rain_min: {rain_max} <= {rain_min}。"
        )
    if not np.isfinite(flood_max) or flood_max <= 0:
        raise ValueError(
            f"训练集 flood_max 必须为有限正值，当前为 {flood_max}。"
        )

    flood_transform = "log1p" if flood_log1p else "linear"
    target_min = 0.0
    target_max = float(np.log1p(flood_max)) if flood_log1p else float(flood_max)

    stats = {
        "rain_min": float(rain_min),
        "rain_max": float(rain_max),
        "flood_min": 0.0,
        "flood_max": float(flood_max),
        "flood_transform": flood_transform,
        "target_min": float(target_min),
        "target_max": float(target_max),
        "target_is_log1p": bool(flood_log1p),
        "min_flood_depth": float(min_flood_depth),
        "normalization_scope": "training_events_only_full_sequence_in_source_window_config",
        "source_train_event_ids": sorted(int(x) for x in train_events),
        "source_window_config_file": str(window_config.get("_config_file", "")),
        "source_sequence_length": int(
            infer_time_settings_from_window_config(window_config)["expected_seq_len"]
        ),
        "processed_training_time_steps": int(processed_steps),
    }

    stats = validate_normalization_stats(
        stats,
        expected_flood_log1p=flood_log1p,
        min_flood_depth=min_flood_depth,
        expected_train_events=train_events,
    )

    print(
        f"归一化参数: 降雨[{stats['rain_min']:.4f}, {stats['rain_max']:.4f}], "
        f"物理水深[{stats['flood_min']:.4f}, {stats['flood_max']:.4f}], "
        f"target_transform={flood_transform}, "
        f"target范围[{stats['target_min']:.6f}, {stats['target_max']:.6f}]"
    )
    return stats


def load_or_compute_normalization_stats(
    norm_stats_json: str,
    save_dir: str,
    rainfall_base_dir: str,
    flood_base_dir: str,
    train_events: List[int],
    window_config: dict,
    min_flood_depth: float,
    flood_log1p: bool,
    rainfall_subdir: str,
    flood_subdir: str,
) -> Tuple[dict, str, str]:

    if norm_stats_json:
        norm_path = os.path.abspath(norm_stats_json)
        if not os.path.exists(norm_path):
            raise FileNotFoundError(f"公共归一化参数文件不存在: {norm_path}")

        with open(norm_path, "r", encoding="utf-8") as f:
            norm_stats = json.load(f)

        norm_stats = validate_normalization_stats(
            norm_stats,
            expected_flood_log1p=flood_log1p,
            min_flood_depth=min_flood_depth,
            expected_train_events=train_events,
        )
        mode = "loaded_shared_training_statistics"
        print(f"已读取并验证公共归一化参数: {norm_path}")
        return norm_stats, mode, norm_path

    norm_stats = compute_min_max_from_events(
        rainfall_base_dir=rainfall_base_dir,
        flood_base_dir=flood_base_dir,
        train_events=train_events,
        window_config=window_config,
        min_flood_depth=min_flood_depth,
        flood_log1p=flood_log1p,
        rainfall_subdir=rainfall_subdir,
        flood_subdir=flood_subdir,
    )

    os.makedirs(save_dir, exist_ok=True)
    norm_path = os.path.abspath(os.path.join(save_dir, "normalization_stats.json"))
    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2, ensure_ascii=False)

    mode = "computed_from_current_training_events"
    print(f"训练集归一化参数已保存: {norm_path}")
    return norm_stats, mode, norm_path

def generate_patch_indices(height: int, width: int, patch_size: int, stride: int):
    if patch_size > height or patch_size > width:
        raise ValueError(f"patch_size={patch_size} 大于图像尺寸 {height}x{width}")

    row_starts = []
    r = 0
    while r + patch_size <= height:
        row_starts.append(r)
        r += stride
    if row_starts[-1] + patch_size < height:
        row_starts.append(height - patch_size)

    col_starts = []
    c = 0
    while c + patch_size <= width:
        col_starts.append(c)
        c += stride
    if col_starts[-1] + patch_size < width:
        col_starts.append(width - patch_size)

    return [(r, c) for r in row_starts for c in col_starts]


def determine_sequence_length(event_ids: List[int], window_config: dict, expected_seq_len: int, allow_padding: bool) -> int:
    lengths = []
    for e in event_ids:
        event_key = f"Event_{e}"
        if event_key not in window_config["events"]:
            raise ValueError(
                f"{event_key} 不在窗口配置中。正式处理不允许静默跳过事件。"
            )
        try:
            items = build_event_sequence_items(window_config["events"][event_key])
        except Exception as ex:
            raise RuntimeError(f"{event_key} 序列长度检查失败: {ex}") from ex
        if len(items) == 0:
            raise ValueError(f"{event_key} 的窗口序列为空。")
        lengths.append(len(items))

    if len(lengths) == 0:
        raise ValueError("无法确定 sequence length，没有有效事件。")

    unique_lengths = sorted(set(lengths))
    print("\n事件序列长度统计:")
    print(f"  min_seq_len      = {min(lengths)}")
    print(f"  max_seq_len      = {max(lengths)}")
    print(f"  unique lengths   = {unique_lengths}")
    print(f"  expected_seq_len = {expected_seq_len}")

    max_seq_len = int(expected_seq_len) if expected_seq_len > 0 else max(lengths)

    if max(lengths) > max_seq_len:
        raise ValueError(
            f"存在事件长度超过 max_seq_len={max_seq_len}，当前 max={max(lengths)}，"
            f"请检查 window_config 或调大 --expected_seq_len。"
        )

    if len(set(lengths)) > 1 or any(x != max_seq_len for x in lengths):
        if not allow_padding:
            raise ValueError(
                f"事件长度不完全等于 expected_seq_len={max_seq_len}，当前长度集合={unique_lengths}。"
                f"本研究主实验不建议 padding；如确需临时处理，请添加 --allow_padding。"
            )
        print("警告: 事件长度不完全一致，将使用 padding + sequence_valid_mask。")

    return max_seq_len

def read_event_full_sequence(
    rainfall_base_dir: str,
    flood_base_dir: str,
    event_id: int,
    window_config: dict,
    norm_stats: dict,
    min_flood_depth: float,
    max_seq_len: int,
    warmup_steps: int,
    main_start_step: int,
    main_end_step: int,
    rainfall_subdir: str = "rainfall",
    flood_subdir: str = "result",
):
    event_key = f"Event_{event_id}"
    if event_key not in window_config["events"]:
        raise ValueError(f"{event_key} 不在窗口配置中")

    event_info = window_config["events"][event_key]
    seq_items = build_event_sequence_items(event_info)

    if len(seq_items) == 0:
        raise ValueError(f"{event_key} 没有可用时间步")
    if len(seq_items) > max_seq_len:
        raise ValueError(f"{event_key} 序列长度 {len(seq_items)} 大于 max_seq_len={max_seq_len}")

    # 主实验建议 JSON flags 与参数一致；如果 allow_padding 或特殊 JSON 可关闭该检查，但默认严格。
    if len(seq_items) == max_seq_len:
        validate_time_masks_against_json(event_info, max_seq_len, warmup_steps, main_start_step, main_end_step)

    rain_dir = os.path.join(rainfall_base_dir, event_key, rainfall_subdir)
    flood_dir = os.path.join(flood_base_dir, event_key, flood_subdir)

    rm = float(norm_stats["rain_min"])
    rM = float(norm_stats["rain_max"])

    rain_list = []
    flood_list = []
    valid_list = []

    time_indices = np.full((max_seq_len,), -1, dtype=np.int32)
    window_relative_indices = np.full((max_seq_len,), -1, dtype=np.int32)
    sequence_position = np.full((max_seq_len,), -1, dtype=np.int32)
    is_core_window = np.zeros((max_seq_len,), dtype=bool)
    is_pre_context = np.zeros((max_seq_len,), dtype=bool)
    is_post_context = np.zeros((max_seq_len,), dtype=bool)

    reference_shape = None

    for i, item in enumerate(seq_items):
        rain_path = os.path.join(rain_dir, item["rainfall_file"])
        flood_path = os.path.join(flood_dir, item["flood_file"])

        if not os.path.exists(rain_path):
            raise FileNotFoundError(f"降雨文件不存在: {rain_path}")
        if not os.path.exists(flood_path):
            raise FileNotFoundError(f"淹没文件不存在: {flood_path}")

        rain_raw, _ = ASCReader.read_asc(rain_path)
        flood_raw, _ = ASCReader.read_asc(flood_path)

        if reference_shape is None:
            reference_shape = rain_raw.shape
        if rain_raw.shape != reference_shape:
            raise ValueError(f"{event_key} 降雨尺寸不一致: {rain_raw.shape} vs {reference_shape}")
        if flood_raw.shape != reference_shape:
            raise ValueError(f"{event_key} 洪水尺寸与降雨不一致: {flood_raw.shape} vs {reference_shape}")

        flood_target = build_flood_target(flood_raw, min_flood_depth)
        target_valid = build_target_valid_mask(flood_raw)

        rain_norm = np.nan_to_num((rain_raw - rm) / (rM - rm + 1e-8), nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        rain_norm = np.clip(rain_norm, 0.0, 1.0)
        flood_norm = transform_and_normalize_flood_target(flood_target, norm_stats)

        rain_list.append(rain_norm.astype(np.float32))
        flood_list.append(flood_norm.astype(np.float32))
        valid_list.append(target_valid.astype(bool))

        time_indices[i] = int(item["time_index"])
        window_relative_indices[i] = int(item["window_relative_index"])
        sequence_position[i] = int(item["sequence_position"])
        is_core_window[i] = bool(item["is_core_window"])
        is_pre_context[i] = bool(item["is_pre_context"])
        is_post_context[i] = bool(item["is_post_context"])

    height, width = reference_shape
    actual_seq_len = len(rain_list)

    rain_seq_norm = np.zeros((max_seq_len, height, width), dtype=np.float32)
    flood_seq_norm = np.zeros((max_seq_len, height, width), dtype=np.float32)
    target_valid_seq = np.zeros((max_seq_len, height, width), dtype=bool)

    rain_seq_norm[:actual_seq_len] = np.stack(rain_list, axis=0)
    flood_seq_norm[:actual_seq_len] = np.stack(flood_list, axis=0)
    target_valid_seq[:actual_seq_len] = np.stack(valid_list, axis=0)

    sequence_valid, warmup_time_mask, main_eval_time_mask, loss_time_weight = make_time_masks(
        max_seq_len=max_seq_len,
        actual_seq_len=actual_seq_len,
        warmup_steps=warmup_steps,
        main_start_step=main_start_step,
        main_end_step=main_end_step,
    )

    return {
        "rain_seq_norm": rain_seq_norm,
        "flood_seq_norm": flood_seq_norm,
        "target_valid_seq": target_valid_seq,
        "sequence_valid": sequence_valid,
        "warmup_time_mask": warmup_time_mask,
        "main_eval_time_mask": main_eval_time_mask,
        "loss_time_weight": loss_time_weight,
        "time_indices": time_indices,
        "window_relative_indices": window_relative_indices,
        "sequence_position": sequence_position,
        "is_core_window": is_core_window,
        "is_pre_context": is_pre_context,
        "is_post_context": is_post_context,
        "height": height,
        "width": width,
        "actual_seq_len": actual_seq_len,
    }


def append_batch_to_h5(datasets: Dict[str, h5py.Dataset], buffers: Dict[str, list], info_batch: list):
    if len(buffers["input"]) == 0:
        return

    current_size = datasets["input"].shape[0]
    batch_n = len(buffers["input"])
    new_size = current_size + batch_n

    for key in [
        "input", "target", "target_valid_mask", "region_mask_patch",
        "sequence_valid_mask", "warmup_time_mask", "main_eval_time_mask", "loss_time_weight",
        "time_index", "window_relative_index", "sequence_position",
        "is_core_window", "is_pre_context", "is_post_context",
        "event_id", "row_start", "col_start", "actual_seq_len"
    ]:
        datasets[key].resize(new_size, axis=0)

    datasets["input"][current_size:new_size] = np.asarray(buffers["input"], dtype=np.float32)
    datasets["target"][current_size:new_size] = np.asarray(buffers["target"], dtype=np.float32)
    datasets["target_valid_mask"][current_size:new_size] = np.asarray(buffers["target_valid_mask"], dtype=bool)
    datasets["region_mask_patch"][current_size:new_size] = np.asarray(buffers["region_mask_patch"], dtype=bool)

    datasets["sequence_valid_mask"][current_size:new_size] = np.asarray(buffers["sequence_valid_mask"], dtype=bool)
    datasets["warmup_time_mask"][current_size:new_size] = np.asarray(buffers["warmup_time_mask"], dtype=bool)
    datasets["main_eval_time_mask"][current_size:new_size] = np.asarray(buffers["main_eval_time_mask"], dtype=bool)
    datasets["loss_time_weight"][current_size:new_size] = np.asarray(buffers["loss_time_weight"], dtype=np.float32)

    datasets["time_index"][current_size:new_size] = np.asarray(buffers["time_index"], dtype=np.int32)
    datasets["window_relative_index"][current_size:new_size] = np.asarray(buffers["window_relative_index"], dtype=np.int32)
    datasets["sequence_position"][current_size:new_size] = np.asarray(buffers["sequence_position"], dtype=np.int32)
    datasets["is_core_window"][current_size:new_size] = np.asarray(buffers["is_core_window"], dtype=bool)
    datasets["is_pre_context"][current_size:new_size] = np.asarray(buffers["is_pre_context"], dtype=bool)
    datasets["is_post_context"][current_size:new_size] = np.asarray(buffers["is_post_context"], dtype=bool)

    datasets["event_id"][current_size:new_size] = [x["event_id"] for x in info_batch]
    datasets["row_start"][current_size:new_size] = [x["row_start"] for x in info_batch]
    datasets["col_start"][current_size:new_size] = [x["col_start"] for x in info_batch]
    datasets["actual_seq_len"][current_size:new_size] = [x["actual_seq_len"] for x in info_batch]

    for v in buffers.values():
        v.clear()
    info_batch.clear()


def process_and_save_sequence_dataset(
    rainfall_base_dir: str,
    flood_base_dir: str,
    event_ids: List[int],
    norm_stats: dict,
    save_dir: str,
    split_name: str,
    window_config: dict,
    max_seq_len: int,
    warmup_steps: int,
    main_start_step: int,
    main_end_step: int,
    patch_size: int,
    stride: int,
    min_flood_depth: float,
    min_valid_ratio: float,
    topo: dict,
    topo_stats: dict,
    global_region_mask: np.ndarray,
    rainfall_subdir: str = "rainfall",
    flood_subdir: str = "result",
    compression: str = "lzf",
    compression_opts: int = 4,
    chunk_size: int = 64,
    normalization_mode: str = "",
    normalization_stats_file: str = "",
):
    print(f"\n{'=' * 80}")
    print(f"处理 {split_name} 事件级序列数据集")
    print(f"{'=' * 80}")
    print(f"图像尺寸: {global_region_mask.shape[0]} × {global_region_mask.shape[1]}")
    print(f"max_seq_len: {max_seq_len}")
    print(f"warm-up steps: 0" if warmup_steps == 0 else f"warm-up steps: 1–{warmup_steps}")
    print(f"main loss/eval steps: {main_start_step}–{main_end_step}")

    height, width = global_region_mask.shape
    global_dem = topo["dem"]
    global_hand = topo["hand"]
    global_flow_acc = topo["flow_acc"]
    dem_nan_mask = topo["dem_nan_mask"]
    hand_nan_mask = topo["hand_nan_mask"]
    flow_acc_nan_mask = topo["flow_acc_nan_mask"]
    static_valid_mask = topo["static_valid_mask"]

    static_items = {
        "DEM": global_dem,
        "HAND": global_hand,
        "flow_acc": global_flow_acc,
        "dem_nan_mask": dem_nan_mask,
        "hand_nan_mask": hand_nan_mask,
        "flow_acc_nan_mask": flow_acc_nan_mask,
        "static_valid_mask": static_valid_mask,
        "region_mask": global_region_mask,
    }
    for name, arr in static_items.items():
        if arr.shape != global_region_mask.shape:
            raise ValueError(f"全局静态图尺寸不一致: {name}={arr.shape}, region_mask={global_region_mask.shape}")

    patch_indices = generate_patch_indices(height, width, patch_size, stride)
    print(f"每个事件生成 {len(patch_indices)} 个空间 patch")

    split_dir = os.path.join(save_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    h5_path = os.path.join(split_dir, f"{split_name}_data.h5")
    print(f"保存数据到: {h5_path}")

    if os.path.exists(h5_path):
        os.remove(h5_path)
        print(f"已删除旧文件: {h5_path}")

    comp_kwargs = h5_compression_kwargs(compression, compression_opts)
    valid_count = 0

    buffers = {
        "input": [],
        "target": [],
        "target_valid_mask": [],
        "region_mask_patch": [],
        "sequence_valid_mask": [],
        "warmup_time_mask": [],
        "main_eval_time_mask": [],
        "loss_time_weight": [],
        "time_index": [],
        "window_relative_index": [],
        "sequence_position": [],
        "is_core_window": [],
        "is_pre_context": [],
        "is_post_context": [],
    }
    info_batch = []

    chunk_input = (1, max_seq_len, 1, patch_size, patch_size)
    chunk_target = (1, max_seq_len, 1, patch_size, patch_size)
    chunk_region = (1, 1, patch_size, patch_size)
    chunk_seq = (1024, max_seq_len)
    chunk_info = (1024,)

    with h5py.File(h5_path, "w") as hf:
        g_global = hf.create_group("global")
        g_global.create_dataset("dem", data=global_dem.astype(np.float32), **comp_kwargs)
        g_global.create_dataset("hand", data=global_hand.astype(np.float32), **comp_kwargs)
        g_global.create_dataset("flow_acc", data=global_flow_acc.astype(np.float32), **comp_kwargs)
        g_global.create_dataset("region_mask", data=global_region_mask.astype(bool), **comp_kwargs)
        g_global.create_dataset("static_valid_mask", data=static_valid_mask.astype(bool), **comp_kwargs)
        g_global.create_dataset("dem_nan_mask", data=dem_nan_mask.astype(bool), **comp_kwargs)
        g_global.create_dataset("hand_nan_mask", data=hand_nan_mask.astype(bool), **comp_kwargs)
        g_global.create_dataset("flow_acc_nan_mask", data=flow_acc_nan_mask.astype(bool), **comp_kwargs)

        input_dset = hf.create_dataset(
            "input", shape=(0, max_seq_len, 1, patch_size, patch_size),
            maxshape=(None, max_seq_len, 1, patch_size, patch_size),
            dtype="float32", chunks=chunk_input, **comp_kwargs
        )
        target_dset = hf.create_dataset(
            "target", shape=(0, max_seq_len, 1, patch_size, patch_size),
            maxshape=(None, max_seq_len, 1, patch_size, patch_size),
            dtype="float32", chunks=chunk_target, **comp_kwargs
        )
        target_valid_mask_dset = hf.create_dataset(
            "target_valid_mask", shape=(0, max_seq_len, 1, patch_size, patch_size),
            maxshape=(None, max_seq_len, 1, patch_size, patch_size),
            dtype="bool", chunks=chunk_target, **comp_kwargs
        )
        region_mask_patch_dset = hf.create_dataset(
            "region_mask_patch", shape=(0, 1, patch_size, patch_size),
            maxshape=(None, 1, patch_size, patch_size), dtype="bool", chunks=chunk_region, **comp_kwargs
        )

        sequence_valid_mask_dset = hf.create_dataset(
            "sequence_valid_mask", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        warmup_time_mask_dset = hf.create_dataset(
            "warmup_time_mask", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        main_eval_time_mask_dset = hf.create_dataset(
            "main_eval_time_mask", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        loss_time_weight_dset = hf.create_dataset(
            "loss_time_weight", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="float32", chunks=chunk_seq, **comp_kwargs
        )

        time_index_dset = hf.create_dataset(
            "sample_info/time_index", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="int32", chunks=chunk_seq, **comp_kwargs
        )
        window_relative_index_dset = hf.create_dataset(
            "sample_info/window_relative_index", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="int32", chunks=chunk_seq, **comp_kwargs
        )
        sequence_position_dset = hf.create_dataset(
            "sample_info/sequence_position", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="int32", chunks=chunk_seq, **comp_kwargs
        )
        is_core_window_dset = hf.create_dataset(
            "sample_info/is_core_window", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        is_pre_context_dset = hf.create_dataset(
            "sample_info/is_pre_context", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        is_post_context_dset = hf.create_dataset(
            "sample_info/is_post_context", shape=(0, max_seq_len), maxshape=(None, max_seq_len),
            dtype="bool", chunks=chunk_seq, **comp_kwargs
        )
        event_id_dset = hf.create_dataset(
            "sample_info/event_id", shape=(0,), maxshape=(None,), dtype="int32", chunks=chunk_info, **comp_kwargs
        )
        row_start_dset = hf.create_dataset(
            "sample_info/row_start", shape=(0,), maxshape=(None,), dtype="int32", chunks=chunk_info, **comp_kwargs
        )
        col_start_dset = hf.create_dataset(
            "sample_info/col_start", shape=(0,), maxshape=(None,), dtype="int32", chunks=chunk_info, **comp_kwargs
        )
        actual_seq_len_dset = hf.create_dataset(
            "sample_info/actual_seq_len", shape=(0,), maxshape=(None,), dtype="int32", chunks=chunk_info, **comp_kwargs
        )

        datasets = {
            "input": input_dset,
            "target": target_dset,
            "target_valid_mask": target_valid_mask_dset,
            "region_mask_patch": region_mask_patch_dset,
            "sequence_valid_mask": sequence_valid_mask_dset,
            "warmup_time_mask": warmup_time_mask_dset,
            "main_eval_time_mask": main_eval_time_mask_dset,
            "loss_time_weight": loss_time_weight_dset,
            "time_index": time_index_dset,
            "window_relative_index": window_relative_index_dset,
            "sequence_position": sequence_position_dset,
            "is_core_window": is_core_window_dset,
            "is_pre_context": is_pre_context_dset,
            "is_post_context": is_post_context_dset,
            "event_id": event_id_dset,
            "row_start": row_start_dset,
            "col_start": col_start_dset,
            "actual_seq_len": actual_seq_len_dset,
        }

        static_inputs = ["DEM", "HAND", "flow_acc"]
        main_window_hours = main_end_step - main_start_step + 1

        # attrs: 尽量写清楚，方便论文和复现实验追踪。
        hf.attrs["task"] = (
            f"event-level causal sequence modelling using rainfall-defined main window: "
            f"Rain[1:{max_seq_len}] + DEM/HAND/flow_acc -> Flood[1:{max_seq_len}]."
        )
        hf.attrs["scientific_design"] = (
            "The main prediction window is selected from rain-gauge observations only, "
            "not from simulated inundation labels. Warm-up steps initialize latent hydrological state."
        )
        hf.attrs["causal_note"] = (
            "A causal models must predict Flood[t] using only Rain[1:t] and hidden state, not future Rain[t+1:T]."
        )
        hf.attrs["loss_design"] = (
            f"Steps 1-{warmup_steps} are warm-up only; steps {main_start_step}-{main_end_step} "
            "are used for main loss/evaluation."
            if warmup_steps > 0 else
            f"No warm-up; steps {main_start_step}-{main_end_step} are used for main loss/evaluation."
        )
        hf.attrs["data_format"] = "event_patch_sequence_rainfall_defined_main12_variable_warmup"
        hf.attrs["input_shape_meaning"] = "[N, T, 1, H, W]"
        hf.attrs["target_shape_meaning"] = "[N, T, 1, H, W]"
        hf.attrs["topo_storage"] = "global/dem, global/hand, global/flow_acc"

        hf.attrs["window_config_file"] = str(window_config.get("_config_file", ""))
        hf.attrs["window_config_parameters_json"] = json.dumps(window_config.get("parameters", {}), ensure_ascii=False)
        hf.attrs["event_split_file"] = str(window_config.get("_split_csv_file", ""))
        hf.attrs["dataset_split"] = str(split_name)
        hf.attrs["split_event_ids_json"] = json.dumps(sorted(int(x) for x in event_ids), ensure_ascii=False)
        hf.attrs["normalization_mode"] = str(normalization_mode)
        hf.attrs["normalization_stats_file"] = str(normalization_stats_file)
        hf.attrs["normalization_source_window_config"] = str(norm_stats.get("source_window_config_file", ""))
        hf.attrs["normalization_source_train_event_ids_json"] = json.dumps(
            norm_stats.get("source_train_event_ids", []), ensure_ascii=False
        )

        hf.attrs["rain_min"] = norm_stats["rain_min"]
        hf.attrs["rain_max"] = norm_stats["rain_max"]
        hf.attrs["flood_min"] = norm_stats["flood_min"]
        hf.attrs["flood_max"] = norm_stats["flood_max"]
        hf.attrs["flood_transform"] = norm_stats.get("flood_transform", "linear")
        hf.attrs["target_min"] = norm_stats.get("target_min", norm_stats["flood_min"])
        hf.attrs["target_max"] = norm_stats.get("target_max", norm_stats["flood_max"])
        hf.attrs["target_is_log1p"] = bool(norm_stats.get("target_is_log1p", False))

        hf.attrs["dem_min"] = topo_stats["dem_min"]
        hf.attrs["dem_max"] = topo_stats["dem_max"]
        hf.attrs["hand_min"] = topo_stats["hand_min"]
        hf.attrs["hand_max"] = topo_stats["hand_max"]
        hf.attrs["hand_clip_max_percentile"] = topo_stats["hand_clip_max_percentile"]
        hf.attrs["flow_acc_min_log1p"] = topo_stats["flow_acc_min_log1p"]
        hf.attrs["flow_acc_max_log1p"] = topo_stats["flow_acc_max_log1p"]
        hf.attrs["flow_acc_clip_max_percentile"] = topo_stats["flow_acc_clip_max_percentile"]
        hf.attrs["flow_acc_use_log1p"] = bool(topo_stats["flow_acc_use_log1p"])

        hf.attrs["sequence_length"] = max_seq_len
        hf.attrs["max_seq_len"] = max_seq_len
        hf.attrs["expected_seq_len"] = max_seq_len
        hf.attrs["warmup_steps"] = warmup_steps
        hf.attrs["main_start_step"] = main_start_step
        hf.attrs["main_end_step"] = main_end_step
        hf.attrs["main_window_hours"] = main_window_hours
        hf.attrs["patch_size"] = patch_size
        hf.attrs["stride"] = stride
        hf.attrs["min_flood_depth"] = min_flood_depth
        hf.attrs["min_valid_ratio"] = min_valid_ratio
        hf.attrs["image_height"] = height
        hf.attrs["image_width"] = width
        hf.attrs["num_patches_per_event"] = len(patch_indices)
        hf.attrs["input_channels_saved"] = 1
        hf.attrs["static_channels_for_model"] = len(static_inputs)
        hf.attrs["target_channels"] = 1
        hf.attrs["static_inputs"] = ",".join(static_inputs)
        hf.attrs["use_all_available_steps"] = True
        hf.attrs["ignore_is_core_window_for_loss"] = True
        hf.attrs["warmup_ablation_note"] = (
            "For fair warm-up comparison, use the same main physical window across warm0/warm3/warm6 JSONs; "
            "only the antecedent causal warm-up length changes."
        )

        if norm_stats.get("flood_transform", "linear") == "log1p":
            hf.attrs["target_channel_0"] = "normalized_log1p_flood_depth_sequence"
            hf.attrs["inverse_target_transform"] = "depth = expm1(target_norm * (target_max - target_min) + target_min)"
            hf.attrs["dry_threshold_norm"] = np.log1p(min_flood_depth) / (norm_stats["target_max"] - norm_stats["target_min"] + 1e-8)
        else:
            hf.attrs["target_channel_0"] = "normalized_linear_flood_depth_sequence"
            hf.attrs["inverse_target_transform"] = "depth = target_norm * (flood_max - flood_min) + flood_min"
            hf.attrs["dry_threshold_norm"] = min_flood_depth / (norm_stats["flood_max"] - norm_stats["flood_min"] + 1e-8)

        for e in tqdm(event_ids, desc=f"处理 {split_name} 事件"):
            event_key = f"Event_{e}"
            if event_key not in window_config["events"]:
                raise ValueError(
                    f"{split_name} 中的 {event_key} 不在窗口配置中。"
                    "正式事件级处理不允许静默删除事件。"
                )

            event_sample_count_before = valid_count
            try:
                event_seq = read_event_full_sequence(
                    rainfall_base_dir=rainfall_base_dir,
                    flood_base_dir=flood_base_dir,
                    event_id=e,
                    window_config=window_config,
                    norm_stats=norm_stats,
                    min_flood_depth=min_flood_depth,
                    max_seq_len=max_seq_len,
                    warmup_steps=warmup_steps,
                    main_start_step=main_start_step,
                    main_end_step=main_end_step,
                    rainfall_subdir=rainfall_subdir,
                    flood_subdir=flood_subdir,
                )
            except Exception as ex:
                raise RuntimeError(
                    f"{split_name} 中的 {event_key} 读取失败。"
                    "正式事件级处理不允许静默删除事件。"
                    f"原始错误: {ex}"
                ) from ex

            rain_seq = event_seq["rain_seq_norm"]
            flood_seq = event_seq["flood_seq_norm"]
            target_valid_seq = event_seq["target_valid_seq"]

            sequence_valid = event_seq["sequence_valid"]
            warmup_time_mask = event_seq["warmup_time_mask"]
            main_eval_time_mask = event_seq["main_eval_time_mask"]
            loss_time_weight = event_seq["loss_time_weight"]

            time_indices = event_seq["time_indices"]
            window_relative_indices = event_seq["window_relative_indices"]
            sequence_position = event_seq["sequence_position"]
            is_core_window = event_seq["is_core_window"]
            is_pre_context = event_seq["is_pre_context"]
            is_post_context = event_seq["is_post_context"]
            actual_seq_len = event_seq["actual_seq_len"]

            if rain_seq.shape[1:] != global_region_mask.shape:
                raise ValueError(f"{event_key} 降雨序列尺寸与 region_mask 不一致: {rain_seq.shape[1:]} vs {global_region_mask.shape}")

            for row_start, col_start in patch_indices:
                spatial_mask = global_region_mask[row_start:row_start + patch_size, col_start:col_start + patch_size]
                spatial_valid_ratio = float(spatial_mask.mean())
                if spatial_valid_ratio < min_valid_ratio:
                    continue

                rain_patch = rain_seq[:, row_start:row_start + patch_size, col_start:col_start + patch_size]
                flood_patch = flood_seq[:, row_start:row_start + patch_size, col_start:col_start + patch_size]
                target_valid_patch = target_valid_seq[:, row_start:row_start + patch_size, col_start:col_start + patch_size]

                valid_time_mask = sequence_valid[:, None, None]
                combined_valid = valid_time_mask & spatial_mask[None, :, :] & target_valid_patch
                combined_valid_ratio = float(combined_valid.mean())
                if combined_valid_ratio < min_valid_ratio:
                    continue

                buffers["input"].append(rain_patch[:, np.newaxis, :, :].astype(np.float32))
                buffers["target"].append(flood_patch[:, np.newaxis, :, :].astype(np.float32))
                buffers["target_valid_mask"].append(target_valid_patch[:, np.newaxis, :, :].astype(bool))
                buffers["region_mask_patch"].append(spatial_mask[np.newaxis, :, :].astype(bool))

                buffers["sequence_valid_mask"].append(sequence_valid.astype(bool))
                buffers["warmup_time_mask"].append(warmup_time_mask.astype(bool))
                buffers["main_eval_time_mask"].append(main_eval_time_mask.astype(bool))
                buffers["loss_time_weight"].append(loss_time_weight.astype(np.float32))

                buffers["time_index"].append(time_indices.astype(np.int32))
                buffers["window_relative_index"].append(window_relative_indices.astype(np.int32))
                buffers["sequence_position"].append(sequence_position.astype(np.int32))
                buffers["is_core_window"].append(is_core_window.astype(bool))
                buffers["is_pre_context"].append(is_pre_context.astype(bool))
                buffers["is_post_context"].append(is_post_context.astype(bool))

                info_batch.append({
                    "event_id": int(e),
                    "row_start": int(row_start),
                    "col_start": int(col_start),
                    "actual_seq_len": int(actual_seq_len),
                })

                valid_count += 1
                if len(buffers["input"]) >= chunk_size:
                    append_batch_to_h5(datasets, buffers, info_batch)

            event_sample_count = valid_count - event_sample_count_before
            if event_sample_count <= 0:
                raise ValueError(
                    f"{split_name} 中的 {event_key} 未生成任何有效 patch。"
                    "请检查 region mask、min_valid_ratio、target_valid_mask 与栅格完整性。"
                )

            del event_seq, rain_seq, flood_seq, target_valid_seq

        append_batch_to_h5(datasets, buffers, info_batch)
        hf.attrs["num_samples"] = valid_count

    print(f"\n{split_name} 有效序列样本数: {valid_count}")
    if valid_count == 0:
        raise ValueError(f"{split_name} 数据集没有有效样本")

    file_size_gb = os.path.getsize(h5_path) / 1024 ** 3
    print(f"{split_name} HDF5 文件大小: {file_size_gb:.2f} GB")
    print(f"✓ {split_name} 事件级序列数据集保存完成")
    return valid_count


# =========================================================
# 12. 主程序
# =========================================================
def validate_time_settings(expected_seq_len: int, warmup_steps: int, main_start_step: int, main_end_step: int):
    if expected_seq_len <= 0:
        raise ValueError("expected_seq_len 必须 > 0。")
    if warmup_steps < 0:
        raise ValueError("warmup_steps 不能为负数。")
    if main_start_step < 1 or main_end_step < main_start_step:
        raise ValueError("main_start_step / main_end_step 设置不合法。")
    if warmup_steps > 0 and warmup_steps >= main_start_step:
        raise ValueError(f"warmup_steps={warmup_steps} 应小于 main_start_step={main_start_step}。")
    if warmup_steps == 0 and main_start_step != 1:
        raise ValueError("warmup_steps=0 时，建议 main_start_step=1，以保证无 warm-up 的主窗口从序列首步开始。")
    if main_end_step > expected_seq_len:
        raise ValueError(f"main_end_step={main_end_step} 不能超过 expected_seq_len={expected_seq_len}。")
    if main_start_step != warmup_steps + 1:
        raise ValueError(
            f"为保证 warm-up 消融可比，main_start_step 应等于 warmup_steps + 1。"
            f"当前 main_start_step={main_start_step}, warmup_steps={warmup_steps}。"
        )
    if main_end_step != expected_seq_len:
        raise ValueError(
            f"rainfall-response window JSON 应使 main_end_step == expected_seq_len。"
            f"当前 main_end_step={main_end_step}, expected_seq_len={expected_seq_len}。"
        )


def main():
    parser = argparse.ArgumentParser(
        description="基于 rainfall-defined 12h main window + variable warm-up JSON 构建事件级因果序列洪水预测数据集"
    )

    parser.add_argument("--rainfall_dir", type=str, required=True)
    parser.add_argument("--flood_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--window_config", type=str, required=True)
    parser.add_argument("--dem_asc_path", type=str, required=True)
    parser.add_argument("--hand_asc_path", type=str, required=True)
    parser.add_argument("--flow_acc_asc_path", type=str, required=True)
    parser.add_argument(
        "--split_csv_path",
        type=str,
        required=True,
        help="事件级划分表；新版字段应为 event_id + dataset_split。",
    )
    parser.add_argument(
        "--norm_stats_json",
        type=str,
        default="",
        help=(
            "可选的公共归一化参数 JSON。为空时仅基于当前训练事件计算并保存到 "
            "save_dir/normalization_stats.json。正式 warm0/warm3/warm6 消融建议先运行 warm6，"
            "再令 warm3 与 warm0 读取 warm6 生成的同一文件。"
        ),
    )

    parser.add_argument("--rainfall_subdir", type=str, default="rainfall")
    parser.add_argument("--flood_subdir", type=str, default="result")

    parser.add_argument("--auto_time_from_json", action="store_true", default=True)
    parser.add_argument("--manual_time_args", dest="auto_time_from_json", action="store_false")
    parser.add_argument("--expected_seq_len", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=-1)
    parser.add_argument("--main_start_step", type=int, default=-1)
    parser.add_argument("--main_end_step", type=int, default=-1)
    parser.add_argument("--allow_padding", action="store_true", default=False)

    parser.add_argument("--min_flood_depth", type=float, default=0.02)
    parser.add_argument("--flood_log1p", action="store_true", default=True)
    parser.add_argument("--no_flood_log1p", dest="flood_log1p", action="store_false")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--min_valid_ratio", type=float, default=0.02)
    parser.add_argument("--flow_acc_clip_max_percentile", type=float, default=99.5)
    parser.add_argument("--hand_clip_max_percentile", type=float, default=99.5)
    parser.add_argument("--compression", type=str, default="lzf", choices=["gzip", "lzf", "none"])
    parser.add_argument("--compression_opts", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=64)

    args = parser.parse_args()

    window_config = load_window_config(args.window_config)
    window_config["_config_file"] = os.path.abspath(args.window_config)
    window_config["_split_csv_file"] = os.path.abspath(args.split_csv_path)

    if args.auto_time_from_json:
        inferred = infer_time_settings_from_window_config(window_config)
        expected_seq_len = inferred["expected_seq_len"]
        warmup_steps = inferred["warmup_steps"]
        main_start_step = inferred["main_start_step"]
        main_end_step = inferred["main_end_step"]
        print("从窗口 JSON 自动读取时间设置:")
        print(f"  expected_seq_len : {expected_seq_len}")
        print(f"  warmup_steps     : {warmup_steps}")
        print(f"  main_start_step  : {main_start_step}")
        print(f"  main_end_step    : {main_end_step}")
    else:
        if min(args.expected_seq_len, args.warmup_steps, args.main_start_step, args.main_end_step) < 0:
            raise ValueError("manual_time_args 模式下必须显式提供 expected_seq_len, warmup_steps, main_start_step, main_end_step。")
        expected_seq_len = int(args.expected_seq_len)
        warmup_steps = int(args.warmup_steps)
        main_start_step = int(args.main_start_step)
        main_end_step = int(args.main_end_step)

    validate_time_settings(expected_seq_len, warmup_steps, main_start_step, main_end_step)
    compression = None if args.compression == "none" else args.compression

    print("=" * 88)
    print("事件级因果序列洪水预测数据处理：rainfall-defined 12h main + variable warm-up")
    print("=" * 88)
    print(f"rainfall_dir        : {args.rainfall_dir}")
    print(f"flood_dir           : {args.flood_dir}")
    print(f"save_dir            : {args.save_dir}")
    print(f"window_config       : {args.window_config}")
    print(f"split_csv_path      : {args.split_csv_path}")
    print(f"norm_stats_json     : {args.norm_stats_json or '[compute from train]'}")
    print(f"expected_seq_len    : {expected_seq_len}")
    print(f"warmup_steps        : {warmup_steps}")
    print(f"main_start/end      : {main_start_step}/{main_end_step}")
    print(f"patch_size / stride : {args.patch_size} / {args.stride}")
    print(f"min_flood_depth     : {args.min_flood_depth}")
    print(f"flood_log1p         : {args.flood_log1p}")
    print(f"compression         : {args.compression}")
    print("=" * 88)

    train_events, val_events, test_events = load_event_split(
        split_csv_path=args.split_csv_path,
        window_config=window_config,
    )
    print("\n事件划分:")
    print(f"  训练集 ({len(train_events)}): {train_events}")
    print(f"  验证集 ({len(val_events)}): {val_events}")
    print(f"  测试集 ({len(test_events)}): {test_events}")

    all_events = train_events + val_events + test_events
    max_seq_len = determine_sequence_length(all_events, window_config, expected_seq_len, args.allow_padding)

    norm_stats, normalization_mode, normalization_stats_file = load_or_compute_normalization_stats(
        norm_stats_json=args.norm_stats_json,
        save_dir=args.save_dir,
        rainfall_base_dir=args.rainfall_dir,
        flood_base_dir=args.flood_dir,
        train_events=train_events,
        window_config=window_config,
        min_flood_depth=args.min_flood_depth,
        flood_log1p=args.flood_log1p,
        rainfall_subdir=args.rainfall_subdir,
        flood_subdir=args.flood_subdir,
    )

    topo, topo_stats = preprocess_topographic_inputs(
        dem_asc_path=args.dem_asc_path,
        hand_asc_path=args.hand_asc_path,
        flow_acc_asc_path=args.flow_acc_asc_path,
        flow_acc_clip_max_percentile=args.flow_acc_clip_max_percentile,
        hand_clip_max_percentile=args.hand_clip_max_percentile,
    )

    global_region_mask = compute_global_region_mask(
        rainfall_base_dir=args.rainfall_dir,
        event_id=train_events[0],
        window_config=window_config,
        static_valid_mask=topo["static_valid_mask"],
        rainfall_subdir=args.rainfall_subdir,
    )

    train_count = process_and_save_sequence_dataset(
        rainfall_base_dir=args.rainfall_dir,
        flood_base_dir=args.flood_dir,
        event_ids=train_events,
        norm_stats=norm_stats,
        save_dir=args.save_dir,
        split_name="train",
        window_config=window_config,
        max_seq_len=max_seq_len,
        warmup_steps=warmup_steps,
        main_start_step=main_start_step,
        main_end_step=main_end_step,
        patch_size=args.patch_size,
        stride=args.stride,
        min_flood_depth=args.min_flood_depth,
        min_valid_ratio=args.min_valid_ratio,
        topo=topo,
        topo_stats=topo_stats,
        global_region_mask=global_region_mask,
        rainfall_subdir=args.rainfall_subdir,
        flood_subdir=args.flood_subdir,
        compression=compression,
        compression_opts=args.compression_opts,
        chunk_size=args.chunk_size,
        normalization_mode=normalization_mode,
        normalization_stats_file=normalization_stats_file,
    )

    val_count = process_and_save_sequence_dataset(
        rainfall_base_dir=args.rainfall_dir,
        flood_base_dir=args.flood_dir,
        event_ids=val_events,
        norm_stats=norm_stats,
        save_dir=args.save_dir,
        split_name="val",
        window_config=window_config,
        max_seq_len=max_seq_len,
        warmup_steps=warmup_steps,
        main_start_step=main_start_step,
        main_end_step=main_end_step,
        patch_size=args.patch_size,
        stride=args.stride,
        min_flood_depth=args.min_flood_depth,
        min_valid_ratio=args.min_valid_ratio,
        topo=topo,
        topo_stats=topo_stats,
        global_region_mask=global_region_mask,
        rainfall_subdir=args.rainfall_subdir,
        flood_subdir=args.flood_subdir,
        compression=compression,
        compression_opts=args.compression_opts,
        chunk_size=args.chunk_size,
        normalization_mode=normalization_mode,
        normalization_stats_file=normalization_stats_file,
    )

    test_count = process_and_save_sequence_dataset(
        rainfall_base_dir=args.rainfall_dir,
        flood_base_dir=args.flood_dir,
        event_ids=test_events,
        norm_stats=norm_stats,
        save_dir=args.save_dir,
        split_name="test",
        window_config=window_config,
        max_seq_len=max_seq_len,
        warmup_steps=warmup_steps,
        main_start_step=main_start_step,
        main_end_step=main_end_step,
        patch_size=args.patch_size,
        stride=args.stride,
        min_flood_depth=args.min_flood_depth,
        min_valid_ratio=args.min_valid_ratio,
        topo=topo,
        topo_stats=topo_stats,
        global_region_mask=global_region_mask,
        rainfall_subdir=args.rainfall_subdir,
        flood_subdir=args.flood_subdir,
        compression=compression,
        compression_opts=args.compression_opts,
        chunk_size=args.chunk_size,
        normalization_mode=normalization_mode,
        normalization_stats_file=normalization_stats_file,
    )

    config = {
        "task": f"event-level causal sequence modelling: Rain[1:{max_seq_len}] + DEM + HAND + flow_acc -> Flood[1:{max_seq_len}]",
        "description": (
            "Each sample corresponds to one event-patch sequence defined by a rainfall-only main window and causal warm-up. "
            "No previous flood map is used as input. Main loss/evaluation is applied only to the rainfall-response main window."
        ),
        "train_events": train_events,
        "val_events": val_events,
        "test_events": test_events,
        "norm_stats": norm_stats,
        "normalization_mode": normalization_mode,
        "normalization_stats_file": normalization_stats_file,
        "event_split_file": os.path.abspath(args.split_csv_path),
        "topo_stats": topo_stats,
        "window_config_parameters": window_config.get("parameters", {}),
        "dataset_params": {
            "window_config_file": os.path.abspath(args.window_config),
            "event_split_file": os.path.abspath(args.split_csv_path),
            "normalization_mode": normalization_mode,
            "normalization_stats_file": normalization_stats_file,
            "sequence_length": max_seq_len,
            "expected_seq_len": expected_seq_len,
            "warmup_steps": warmup_steps,
            "main_start_step": main_start_step,
            "main_end_step": main_end_step,
            "main_window_hours": main_end_step - main_start_step + 1,
            "patch_size": args.patch_size,
            "stride": args.stride,
            "min_flood_depth": args.min_flood_depth,
            "flood_log1p": args.flood_log1p,
            "target_transform": norm_stats.get("flood_transform", "linear"),
            "target_min": norm_stats.get("target_min", norm_stats["flood_min"]),
            "target_max": norm_stats.get("target_max", norm_stats["flood_max"]),
            "min_valid_ratio": args.min_valid_ratio,
            "compression": args.compression,
            "compression_opts": args.compression_opts,
            "input_shape": "[N, T, 1, H, W]",
            "target_shape": "[N, T, 1, H, W]",
            "dynamic_inputs": ["rainfall"],
            "static_inputs": ["DEM", "HAND", "flow_acc"],
            "loss_time_weight": f"0 for warm-up steps 1-{warmup_steps}; 1 for main steps {main_start_step}-{main_end_step}" if warmup_steps > 0 else f"1 for main steps {main_start_step}-{main_end_step}; no warm-up",
            "main_eval_time_mask": f"True for steps {main_start_step}-{main_end_step}",
            "flow_acc_processing": "force_nonnegative + percentile_clip + log1p + minmax",
            "hand_processing": "force_nonnegative + percentile_clip + minmax",
        },
        "sample_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "total": train_count + val_count + test_count,
        },
    }

    os.makedirs(args.save_dir, exist_ok=True)
    config_pkl = os.path.join(args.save_dir, "dataset_config.pkl")
    config_json = os.path.join(args.save_dir, "dataset_config.json")

    with open(config_pkl, "wb") as f:
        pickle.dump(config, f)
    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print("事件级因果序列数据预处理完成")
    print("=" * 88)
    print(f"训练集: {train_count}")
    print(f"验证集: {val_count}")
    print(f"测试集: {test_count}")
    print(f"总计: {train_count + val_count + test_count}")
    print(f"序列长度: {max_seq_len}")
    print(f"warm-up: {warmup_steps}")
    print(f"main loss/eval: {main_start_step}–{main_end_step}")
    print(f"配置文件: {config_json}")
    print(f"归一化模式: {normalization_mode}")
    print(f"归一化参数: {normalization_stats_file}")
    print(f"训练集 H5: {os.path.join(args.save_dir, 'train', 'train_data.h5')}")
    print(f"验证集 H5: {os.path.join(args.save_dir, 'val', 'val_data.h5')}")
    print(f"测试集 H5: {os.path.join(args.save_dir, 'test', 'test_data.h5')}")


if __name__ == "__main__":
    main()
