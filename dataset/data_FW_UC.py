from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


# =============================================================================
# Utilities
# =============================================================================

def h5_compression_kwargs(
    compression: Optional[str],
    compression_opts: Optional[int] = None,
) -> dict:
    if compression is None or str(compression).lower() == "none":
        return {}
    compression = str(compression).lower()
    if compression == "gzip":
        return {"compression": "gzip", "compression_opts": compression_opts}
    if compression == "lzf":
        return {"compression": "lzf"}
    raise ValueError(f"Unsupported compression: {compression}")


def decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def normalize_path(path: str) -> str:
    return os.path.abspath(os.path.normpath(path))


def relative_or_absolute_path(target_path: str, reference_dir: str) -> Dict[str, str]:
    target_abs = normalize_path(target_path)
    reference_abs = normalize_path(reference_dir)
    try:
        rel = os.path.relpath(target_abs, reference_abs)
    except ValueError:
        rel = ""
    return {"absolute": target_abs, "relative_to_index_dir": rel}


def stable_metadata_fingerprint(h5_path: str) -> str:
    """Hash file metadata and scientifically relevant HDF5 attributes, not raster bytes."""
    h5_path = normalize_path(h5_path)
    stat = os.stat(h5_path)
    payload = {
        "path": h5_path,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    with h5py.File(h5_path, "r") as hf:
        payload["input_shape"] = tuple(int(x) for x in hf["input"].shape)
        payload["target_shape"] = tuple(int(x) for x in hf["target"].shape)
        for key in [
            "dataset_split",
            "sequence_length",
            "max_seq_len",
            "warmup_steps",
            "main_start_step",
            "main_end_step",
            "main_window_hours",
            "patch_size",
            "stride",
            "rain_min",
            "rain_max",
            "flood_min",
            "flood_max",
            "flood_transform",
            "target_min",
            "target_max",
            "min_flood_depth",
            "event_split_file",
            "window_config_file",
        ]:
            if key in hf.attrs:
                payload[key] = decode_attr(hf.attrs[key])
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =============================================================================
# Source HDF5 validation
# =============================================================================

REQUIRED_SOURCE_KEYS = [
    "input",
    "target",
    "target_valid_mask",
    "region_mask_patch",
    "sequence_valid_mask",
    "main_eval_time_mask",
    "sample_info/event_id",
    "sample_info/row_start",
    "sample_info/col_start",
    "global/dem",
    "global/hand",
    "global/flow_acc",
]


@dataclass(frozen=True)
class SourceInfo:
    split_name: str
    source_h5_path: str
    n_source_samples: int
    sequence_length: int
    patch_size: int
    main_start_step: int
    main_end_step: int
    main_window_hours: int
    warmup_steps: int
    flood_transform: str
    target_min: float
    target_max: float
    rain_min: float
    rain_max: float
    flood_min: float
    flood_max: float
    min_flood_depth: float
    metadata_fingerprint: str


def _require_dataset_shape(hf: h5py.File, key: str, expected_ndim: int):
    if key not in hf:
        raise KeyError(f"Source HDF5 is missing required key: {key}")
    if hf[key].ndim != expected_ndim:
        raise ValueError(
            f"{key} must have ndim={expected_ndim}, got shape={hf[key].shape}"
        )


def inspect_source_h5(source_h5_path: str, expected_split: str) -> SourceInfo:
    source_h5_path = normalize_path(source_h5_path)
    if not os.path.exists(source_h5_path):
        raise FileNotFoundError(f"Source HDF5 does not exist: {source_h5_path}")

    with h5py.File(source_h5_path, "r") as hf:
        for key in REQUIRED_SOURCE_KEYS:
            if key not in hf:
                raise KeyError(f"{source_h5_path} is missing required key: {key}")

        _require_dataset_shape(hf, "input", 5)
        _require_dataset_shape(hf, "target", 5)
        _require_dataset_shape(hf, "target_valid_mask", 5)
        _require_dataset_shape(hf, "region_mask_patch", 4)
        _require_dataset_shape(hf, "sequence_valid_mask", 2)
        _require_dataset_shape(hf, "main_eval_time_mask", 2)

        input_shape = tuple(int(x) for x in hf["input"].shape)
        target_shape = tuple(int(x) for x in hf["target"].shape)
        if input_shape != target_shape:
            raise ValueError(
                f"input and target shapes must match for event sequences: "
                f"{input_shape} vs {target_shape}"
            )
        if input_shape[2] != 1 or target_shape[2] != 1:
            raise ValueError(
                "FW-UC preprocessing expects one rainfall channel per time step "
                f"and one flood target channel, got input C={input_shape[2]}, "
                f"target C={target_shape[2]}"
            )

        n, t, _, h, w = input_shape
        if h != w:
            raise ValueError(f"Expected square patches, got HxW={h}x{w}")
        if hf["target_valid_mask"].shape != target_shape:
            raise ValueError("target_valid_mask shape does not match target shape")
        if hf["region_mask_patch"].shape != (n, 1, h, w):
            raise ValueError(
                "region_mask_patch must have shape [N,1,H,W], got "
                f"{hf['region_mask_patch'].shape}"
            )
        if hf["sequence_valid_mask"].shape != (n, t):
            raise ValueError("sequence_valid_mask shape does not match [N,T]")
        if hf["main_eval_time_mask"].shape != (n, t):
            raise ValueError("main_eval_time_mask shape does not match [N,T]")

        dataset_split = str(decode_attr(hf.attrs.get("dataset_split", expected_split))).lower()
        if dataset_split != expected_split:
            raise ValueError(
                f"Source split mismatch: expected {expected_split}, HDF5 says {dataset_split}"
            )

        sequence_length = int(hf.attrs.get("sequence_length", hf.attrs.get("max_seq_len", t)))
        if sequence_length != t:
            raise ValueError(
                f"HDF5 sequence_length={sequence_length} but input T={t}"
            )

        main_start_step = int(hf.attrs.get("main_start_step", -1))
        main_end_step = int(hf.attrs.get("main_end_step", -1))
        main_window_hours = int(
            hf.attrs.get("main_window_hours", main_end_step - main_start_step + 1)
        )
        warmup_steps = int(hf.attrs.get("warmup_steps", main_start_step - 1))

        if not (1 <= main_start_step <= main_end_step <= sequence_length):
            raise ValueError(
                "Invalid main-window attributes: "
                f"main_start={main_start_step}, main_end={main_end_step}, "
                f"sequence_length={sequence_length}"
            )
        if main_window_hours != main_end_step - main_start_step + 1:
            raise ValueError(
                "main_window_hours is inconsistent with main_start/end: "
                f"{main_window_hours} vs {main_end_step-main_start_step+1}"
            )

        flood_transform = str(decode_attr(hf.attrs.get("flood_transform", "linear"))).lower()
        target_min = float(hf.attrs.get("target_min", hf.attrs.get("flood_min", 0.0)))
        target_max = float(hf.attrs["target_max"] if "target_max" in hf.attrs else hf.attrs["flood_max"])
        rain_min = float(hf.attrs["rain_min"])
        rain_max = float(hf.attrs["rain_max"])
        flood_min = float(hf.attrs.get("flood_min", 0.0))
        flood_max = float(hf.attrs["flood_max"])
        min_flood_depth = float(hf.attrs.get("min_flood_depth", 0.02))

        for name, lo, hi in [
            ("rain", rain_min, rain_max),
            ("target", target_min, target_max),
        ]:
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                raise ValueError(f"Invalid {name} normalization range: [{lo}, {hi}]")

    return SourceInfo(
        split_name=expected_split,
        source_h5_path=source_h5_path,
        n_source_samples=n,
        sequence_length=t,
        patch_size=h,
        main_start_step=main_start_step,
        main_end_step=main_end_step,
        main_window_hours=main_window_hours,
        warmup_steps=warmup_steps,
        flood_transform=flood_transform,
        target_min=target_min,
        target_max=target_max,
        rain_min=rain_min,
        rain_max=rain_max,
        flood_min=flood_min,
        flood_max=flood_max,
        min_flood_depth=min_flood_depth,
        metadata_fingerprint=stable_metadata_fingerprint(source_h5_path),
    )


def validate_cross_split_compatibility(infos: Sequence[SourceInfo]):
    if not infos:
        raise ValueError("No source split information was supplied")

    ref = infos[0]
    fields = [
        "sequence_length",
        "patch_size",
        "main_start_step",
        "main_end_step",
        "main_window_hours",
        "warmup_steps",
        "flood_transform",
        "target_min",
        "target_max",
        "rain_min",
        "rain_max",
        "flood_min",
        "flood_max",
        "min_flood_depth",
    ]
    for other in infos[1:]:
        mismatches = []
        for field in fields:
            a = getattr(ref, field)
            b = getattr(other, field)
            if isinstance(a, float) or isinstance(b, float):
                equal = np.isclose(float(a), float(b), rtol=0.0, atol=1e-12)
            else:
                equal = a == b
            if not equal:
                mismatches.append((field, a, b))
        if mismatches:
            text = "; ".join(f"{k}: {a!r} != {b!r}" for k, a, b in mismatches)
            raise ValueError(
                f"Source HDF5 splits are not scientifically compatible: "
                f"{ref.split_name} vs {other.split_name}: {text}"
            )


def load_split_event_ids(source_h5_path: str) -> set:
    """Return unique event IDs represented by one source HDF5 split."""
    with h5py.File(source_h5_path, "r") as hf:
        event_ids = hf["sample_info/event_id"][:].astype(np.int64)
    if event_ids.size == 0:
        raise ValueError(f"Source split contains no event IDs: {source_h5_path}")
    return set(int(x) for x in np.unique(event_ids))


def validate_event_split_disjointness(infos: Sequence[SourceInfo]) -> Dict[str, List[int]]:
    """Strictly re-check event-level train/val/test mutual exclusivity."""
    by_split = {
        info.split_name: load_split_event_ids(info.source_h5_path)
        for info in infos
    }
    required = {"train", "val", "test"}
    if set(by_split) != required:
        raise ValueError(
            f"Expected source splits {sorted(required)}, got {sorted(by_split)}."
        )

    train_events = by_split["train"]
    val_events = by_split["val"]
    test_events = by_split["test"]
    overlaps = {
        "train_val": sorted(train_events & val_events),
        "train_test": sorted(train_events & test_events),
        "val_test": sorted(val_events & test_events),
    }
    bad = {name: ids for name, ids in overlaps.items() if ids}
    if bad:
        raise ValueError(
            "Event-level leakage detected across source splits: " + str(bad)
        )

    return {split: sorted(events) for split, events in by_split.items()}


# =============================================================================
# Temporal index design
# =============================================================================

@dataclass(frozen=True)
class TemporalDesign:
    window_hours: int
    alignment: str
    sequence_length: int
    main_start_step: int
    main_end_step: int
    main_window_hours: int
    target_step_indices_zero_based: Tuple[int, ...]
    rain_step_indices_zero_based: Tuple[Tuple[int, ...], ...]


def build_temporal_design(
    sequence_length: int,
    main_start_step: int,
    main_end_step: int,
    window_hours: int,
    alignment: str,
) -> TemporalDesign:
    if window_hours <= 0:
        raise ValueError("window_hours must be > 0")
    if alignment not in {"end_at_target", "before_target"}:
        raise ValueError("alignment must be 'end_at_target' or 'before_target'")

    target_indices = tuple(range(main_start_step - 1, main_end_step))
    rain_rows: List[Tuple[int, ...]] = []

    for target_idx in target_indices:
        if alignment == "end_at_target":
            rain_end = target_idx
        else:
            rain_end = target_idx - 1
        rain_start = rain_end - window_hours + 1

        if rain_start < 0 or rain_end >= sequence_length:
            raise ValueError(
                "The source event sequence does not contain a full rainfall window "
                f"for target step {target_idx + 1}. Computed rain positions are "
                f"{rain_start + 1}..{rain_end + 1}, source sequence is 1..{sequence_length}. "
                "Use a source warm-up configuration with more antecedent rainfall, "
                "reduce --window_hours, or change --alignment."
            )
        rain_rows.append(tuple(range(rain_start, rain_end + 1)))

    return TemporalDesign(
        window_hours=int(window_hours),
        alignment=str(alignment),
        sequence_length=int(sequence_length),
        main_start_step=int(main_start_step),
        main_end_step=int(main_end_step),
        main_window_hours=int(main_end_step - main_start_step + 1),
        target_step_indices_zero_based=target_indices,
        rain_step_indices_zero_based=tuple(rain_rows),
    )


def validate_source_time_masks(
    source_h5_path: str,
    design: TemporalDesign,
    block_size: int = 4096,
):
    """Strictly ensure every source sample supports the same main and rainfall steps."""
    with h5py.File(source_h5_path, "r") as hf:
        n, t = hf["sequence_valid_mask"].shape
        expected_main = np.zeros((t,), dtype=bool)
        expected_main[list(design.target_step_indices_zero_based)] = True

        required_rain = np.zeros((t,), dtype=bool)
        for row in design.rain_step_indices_zero_based:
            required_rain[list(row)] = True

        for start in tqdm(
            range(0, n, block_size),
            desc=f"Validate masks ({os.path.basename(source_h5_path)})",
            leave=False,
        ):
            end = min(start + block_size, n)
            seq_valid = hf["sequence_valid_mask"][start:end].astype(bool)
            main_mask = hf["main_eval_time_mask"][start:end].astype(bool)

            if not np.all(main_mask == expected_main[None, :]):
                bad_local = np.flatnonzero(np.any(main_mask != expected_main[None, :], axis=1))[0]
                bad_idx = start + int(bad_local)
                raise ValueError(
                    f"Source sample {bad_idx} has a main_eval_time_mask inconsistent "
                    "with HDF5 main_start_step/main_end_step."
                )

            if not np.all(seq_valid[:, list(design.target_step_indices_zero_based)]):
                raise ValueError(
                    f"At least one source sample in rows {start}:{end} has an invalid "
                    "target main-window step."
                )
            if not np.all(seq_valid[:, required_rain]):
                raise ValueError(
                    f"At least one source sample in rows {start}:{end} does not contain "
                    "the complete fixed W-step rainfall sequence. Padding is not permitted in "
                    "the main FW-UC experiment."
                )


# =============================================================================
# Index HDF5 generation
# =============================================================================

INDEX_DATASETS = [
    "source_sample_index",
    "rain_step_indices",
    "target_step_index",
    "sample_info/event_id",
    "sample_info/row_start",
    "sample_info/col_start",
    "sample_info/target_time_index",
    "sample_info/target_sequence_position",
    "sample_info/target_window_relative_index",
    "sample_info/main_relative_step",
]


def _create_index_datasets(
    hf: h5py.File,
    window_hours: int,
    compression_kwargs: dict,
    chunk_rows: int,
) -> Dict[str, h5py.Dataset]:
    chunk_rows = max(int(chunk_rows), 1)
    scalar_chunk = (chunk_rows,)
    window_chunk = (chunk_rows, window_hours)

    out = {
        "source_sample_index": hf.create_dataset(
            "source_sample_index",
            shape=(0,), maxshape=(None,), dtype="int64",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "rain_step_indices": hf.create_dataset(
            "rain_step_indices",
            shape=(0, window_hours),
            maxshape=(None, window_hours),
            dtype="int16", chunks=window_chunk, **compression_kwargs,
        ),
        "target_step_index": hf.create_dataset(
            "target_step_index",
            shape=(0,), maxshape=(None,), dtype="int16",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "event_id": hf.create_dataset(
            "sample_info/event_id",
            shape=(0,), maxshape=(None,), dtype="int32",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "row_start": hf.create_dataset(
            "sample_info/row_start",
            shape=(0,), maxshape=(None,), dtype="int32",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "col_start": hf.create_dataset(
            "sample_info/col_start",
            shape=(0,), maxshape=(None,), dtype="int32",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "target_time_index": hf.create_dataset(
            "sample_info/target_time_index",
            shape=(0,), maxshape=(None,), dtype="int32",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "target_sequence_position": hf.create_dataset(
            "sample_info/target_sequence_position",
            shape=(0,), maxshape=(None,), dtype="int16",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "target_window_relative_index": hf.create_dataset(
            "sample_info/target_window_relative_index",
            shape=(0,), maxshape=(None,), dtype="int16",
            chunks=scalar_chunk, **compression_kwargs,
        ),
        "main_relative_step": hf.create_dataset(
            "sample_info/main_relative_step",
            shape=(0,), maxshape=(None,), dtype="int16",
            chunks=scalar_chunk, **compression_kwargs,
        ),
    }
    return out


def _append_index_block(datasets: Dict[str, h5py.Dataset], arrays: Dict[str, np.ndarray]):
    n_new = int(arrays["source_sample_index"].shape[0])
    if n_new <= 0:
        return
    current = int(datasets["source_sample_index"].shape[0])
    new_size = current + n_new
    for dset in datasets.values():
        dset.resize(new_size, axis=0)

    for key, values in arrays.items():
        datasets[key][current:new_size] = values


def create_split_index(
    source_info: SourceInfo,
    output_h5_path: str,
    design: TemporalDesign,
    compression: Optional[str],
    compression_opts: int,
    source_block_size: int,
    index_chunk_rows: int,
    overwrite: bool,
) -> Dict[str, object]:
    source_path = source_info.source_h5_path
    output_h5_path = normalize_path(output_h5_path)
    os.makedirs(os.path.dirname(output_h5_path), exist_ok=True)

    if os.path.exists(output_h5_path):
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_h5_path}. Use --overwrite to replace it."
            )
        os.remove(output_h5_path)

    validate_source_time_masks(
        source_h5_path=source_path,
        design=design,
        block_size=source_block_size,
    )

    comp_kwargs = h5_compression_kwargs(compression, compression_opts)
    target_steps = np.asarray(design.target_step_indices_zero_based, dtype=np.int16)
    rain_steps = np.asarray(design.rain_step_indices_zero_based, dtype=np.int16)
    main_relative = np.arange(1, design.main_window_hours + 1, dtype=np.int16)

    total_expected = source_info.n_source_samples * design.main_window_hours
    path_info = relative_or_absolute_path(source_path, os.path.dirname(output_h5_path))

    with h5py.File(source_path, "r") as src, h5py.File(output_h5_path, "w") as out:
        datasets = _create_index_datasets(
            out,
            window_hours=design.window_hours,
            compression_kwargs=comp_kwargs,
            chunk_rows=index_chunk_rows,
        )

        # Scientific and reproducibility metadata.
        out.attrs["task"] = (
            "fixed-window U-Net-ConvLSTM single-target flood inundation prediction"
        )
        out.attrs["model_abbreviation"] = "FW-UC"
        out.attrs["data_format"] = "index_view_over_event_patch_sequence_hdf5"
        out.attrs["scientific_design"] = (
            "Each main-window target time is an independent W-step rainfall sequence. "
            "ConvLSTM updates hidden/cell state only inside that local window, "
            "and both states are reset before the next sample."
        )
        out.attrs["causal_note"] = (
            "Rainfall indices never exceed the target-time causal cutoff defined by alignment."
        )
        out.attrs["recurrent_state_within_window"] = True
        out.attrs["recurrent_state_across_windows"] = False
        out.attrs["state_reset_policy"] = (
            "Reset hidden and cell states before every indexed fixed-window sample."
        )
        out.attrs["window_output_policy"] = (
            "Use the final ConvLSTM state after all W rainfall steps to predict one flood map."
        )
        out.attrs["dataset_split"] = source_info.split_name
        out.attrs["source_h5_path_absolute"] = path_info["absolute"]
        out.attrs["source_h5_path_relative_to_index"] = path_info["relative_to_index_dir"]
        out.attrs["source_metadata_fingerprint_sha256"] = source_info.metadata_fingerprint
        out.attrs["source_input_key"] = "/input"
        out.attrs["source_target_key"] = "/target"
        out.attrs["source_target_valid_mask_key"] = "/target_valid_mask"
        out.attrs["source_region_mask_key"] = "/region_mask_patch"
        out.attrs["source_topography_keys"] = "global/dem,global/hand,global/flow_acc"

        out.attrs["window_hours"] = design.window_hours
        out.attrs["alignment"] = design.alignment
        out.attrs["input_shape_meaning"] = "[N_fwuc, W, 1, H, W] assembled on read"
        out.attrs["target_shape_meaning"] = "[N_fwuc, 1, H, W] assembled on read"
        out.attrs["rain_step_indices_are_zero_based"] = True
        out.attrs["target_step_index_is_zero_based"] = True
        out.attrs["source_sequence_length"] = design.sequence_length
        out.attrs["source_main_start_step_one_based"] = design.main_start_step
        out.attrs["source_main_end_step_one_based"] = design.main_end_step
        out.attrs["main_window_hours"] = design.main_window_hours
        out.attrs["patch_size"] = source_info.patch_size
        out.attrs["num_source_event_patch_samples"] = source_info.n_source_samples
        out.attrs["num_fwuc_samples_expected"] = total_expected

        # Copy scientifically relevant normalization metadata.
        for key in [
            "rain_min", "rain_max", "flood_min", "flood_max",
            "flood_transform", "target_min", "target_max",
            "target_is_log1p", "min_flood_depth", "dry_threshold_norm",
            "event_split_file", "window_config_file", "normalization_mode",
            "normalization_stats_file", "split_event_ids_json",
            "dem_min", "dem_max", "hand_min", "hand_max",
            "flow_acc_min_log1p", "flow_acc_max_log1p",
            "hand_clip_max_percentile", "flow_acc_clip_max_percentile",
        ]:
            if key in src.attrs:
                out.attrs[key] = src.attrs[key]

        n_source = source_info.n_source_samples
        block = max(int(source_block_size), 1)

        for start in tqdm(
            range(0, n_source, block),
            desc=f"Build {source_info.split_name} FW-UC index",
        ):
            end = min(start + block, n_source)
            b = end - start
            m = design.main_window_hours

            source_indices = np.repeat(
                np.arange(start, end, dtype=np.int64), m
            )
            rain_idx = np.tile(rain_steps, (b, 1)).astype(np.int16, copy=False)
            target_idx = np.tile(target_steps, b).astype(np.int16, copy=False)
            main_rel = np.tile(main_relative, b).astype(np.int16, copy=False)

            event_ids = np.repeat(
                src["sample_info/event_id"][start:end].astype(np.int32), m
            )
            row_starts = np.repeat(
                src["sample_info/row_start"][start:end].astype(np.int32), m
            )
            col_starts = np.repeat(
                src["sample_info/col_start"][start:end].astype(np.int32), m
            )

            if "sample_info/time_index" in src:
                time_matrix = src["sample_info/time_index"][start:end]
                target_time = time_matrix[:, target_steps].reshape(-1).astype(np.int32)
            else:
                target_time = np.full((b * m,), -1, dtype=np.int32)

            if "sample_info/sequence_position" in src:
                pos_matrix = src["sample_info/sequence_position"][start:end]
                target_position = pos_matrix[:, target_steps].reshape(-1).astype(np.int16)
            else:
                target_position = (target_idx + 1).astype(np.int16)

            if "sample_info/window_relative_index" in src:
                rel_matrix = src["sample_info/window_relative_index"][start:end]
                target_window_rel = rel_matrix[:, target_steps].reshape(-1).astype(np.int16)
            else:
                target_window_rel = target_position.copy()

            arrays = {
                "source_sample_index": source_indices,
                "rain_step_indices": rain_idx,
                "target_step_index": target_idx,
                "event_id": event_ids,
                "row_start": row_starts,
                "col_start": col_starts,
                "target_time_index": target_time,
                "target_sequence_position": target_position,
                "target_window_relative_index": target_window_rel,
                "main_relative_step": main_rel,
            }
            _append_index_block(datasets, arrays)

        actual = int(datasets["source_sample_index"].shape[0])
        if actual != total_expected:
            raise RuntimeError(
                f"Generated FW-UC sample count {actual} != expected {total_expected}"
            )
        out.attrs["num_fwuc_samples"] = actual

    return {
        "split": source_info.split_name,
        "source_h5": source_path,
        "output_index_h5": output_h5_path,
        "source_event_patch_samples": source_info.n_source_samples,
        "main_targets_per_source_sample": design.main_window_hours,
        "fwuc_samples": total_expected,
        "window_hours": design.window_hours,
        "alignment": design.alignment,
        "file_size_mb": os.path.getsize(output_h5_path) / (1024 ** 2),
    }


# =============================================================================
# Verification by assembling real samples
# =============================================================================

def resolve_source_path_from_index(index_h5_path: str, hf: h5py.File) -> str:
    abs_path = str(decode_attr(hf.attrs.get("source_h5_path_absolute", ""))).strip()
    rel_path = str(
        decode_attr(hf.attrs.get("source_h5_path_relative_to_index", ""))
    ).strip()
    if abs_path and os.path.exists(abs_path):
        return normalize_path(abs_path)
    if rel_path:
        candidate = normalize_path(os.path.join(os.path.dirname(index_h5_path), rel_path))
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Cannot resolve source HDF5 from index file. Tried absolute and relative paths."
    )


def verify_index_dataset(index_h5_path: str, n_samples: int, seed: int = 42):
    index_h5_path = normalize_path(index_h5_path)
    with h5py.File(index_h5_path, "r") as idx:
        for key in INDEX_DATASETS:
            if key not in idx:
                raise KeyError(f"Index HDF5 is missing required key: {key}")

        source_path = resolve_source_path_from_index(index_h5_path, idx)
        n = int(idx["source_sample_index"].shape[0])
        k = int(idx.attrs["window_hours"])
        alignment = str(decode_attr(idx.attrs["alignment"]))
        fingerprint = str(decode_attr(idx.attrs["source_metadata_fingerprint_sha256"]))

        if stable_metadata_fingerprint(source_path) != fingerprint:
            raise ValueError(
                "Source HDF5 metadata fingerprint no longer matches the index. "
                "Rebuild the FW-UC index after modifying/replacing source data."
            )

        rng = np.random.default_rng(seed)
        count = min(max(int(n_samples), 1), n)
        chosen = rng.choice(n, size=count, replace=False)

        with h5py.File(source_path, "r") as src:
            patch_size = int(src.attrs.get("patch_size", src["input"].shape[-1]))
            for index_row in chosen:
                source_i = int(idx["source_sample_index"][index_row])
                rain_steps = idx["rain_step_indices"][index_row].astype(np.int64)
                target_step = int(idx["target_step_index"][index_row])

                rain = src["input"][source_i, rain_steps, :, :, :]
                target = src["target"][source_i, target_step, :, :, :]
                target_valid = src["target_valid_mask"][source_i, target_step, :, :, :]
                region = src["region_mask_patch"][source_i]

                if rain.shape != (k, 1, patch_size, patch_size):
                    raise ValueError(
                        f"Assembled rain shape is wrong at index row {index_row}: {rain.shape}"
                    )
                if target.shape != (1, patch_size, patch_size):
                    raise ValueError(
                        f"Assembled target shape is wrong at index row {index_row}: {target.shape}"
                    )
                if target_valid.shape != target.shape or region.shape != target.shape:
                    raise ValueError(
                        f"Mask shape mismatch at index row {index_row}: "
                        f"target={target.shape}, target_valid={target_valid.shape}, region={region.shape}"
                    )
                if not np.all(np.isfinite(rain)) or not np.all(np.isfinite(target)):
                    raise ValueError(
                        f"Non-finite normalized data at index row {index_row}"
                    )

                if alignment == "end_at_target" and int(rain_steps.max()) > target_step:
                    raise ValueError("Future rainfall leakage detected in FW-UC index")
                if alignment == "before_target" and int(rain_steps.max()) >= target_step:
                    raise ValueError("Current/future rainfall leakage detected in FW-UC index")

    print(f"Verified {count} assembled samples: {index_h5_path}")


# =============================================================================
# Main workflow
# =============================================================================

def build_all_splits(args) -> Dict[str, object]:
    split_source_paths = {
        "train": os.path.join(args.source_data_dir, "train", "train_data.h5"),
        "val": os.path.join(args.source_data_dir, "val", "val_data.h5"),
        "test": os.path.join(args.source_data_dir, "test", "test_data.h5"),
    }

    infos = [inspect_source_h5(path, split) for split, path in split_source_paths.items()]
    validate_cross_split_compatibility(infos)
    split_event_ids = validate_event_split_disjointness(infos)
    ref = infos[0]

    design = build_temporal_design(
        sequence_length=ref.sequence_length,
        main_start_step=ref.main_start_step,
        main_end_step=ref.main_end_step,
        window_hours=args.window_hours,
        alignment=args.alignment,
    )

    print("=" * 92)
    print("FW-UC fixed-window recurrent index dataset generation")
    print("=" * 92)
    print(f"Source event-sequence directory : {normalize_path(args.source_data_dir)}")
    print(f"Output directory               : {normalize_path(args.output_dir)}")
    print(f"Source sequence length         : {design.sequence_length}")
    print(f"Source main steps              : {design.main_start_step}-{design.main_end_step}")
    print(f"Main target hours per patch    : {design.main_window_hours}")
    print(f"Fixed ConvLSTM window W    : {design.window_hours}")
    print(f"Temporal alignment             : {design.alignment}")
    print("Recurrent state                 : within-window only; reset between samples")
    print("Target/test leakage             : prohibited by explicit index validation")
    print("=" * 92)

    os.makedirs(args.output_dir, exist_ok=True)
    summaries = []
    info_by_split = {info.split_name: info for info in infos}

    for split in ["train", "val", "test"]:
        out_h5 = os.path.join(args.output_dir, split, f"{split}_fwuc_index.h5")
        summary = create_split_index(
            source_info=info_by_split[split],
            output_h5_path=out_h5,
            design=design,
            compression=None if args.compression == "none" else args.compression,
            compression_opts=args.compression_opts,
            source_block_size=args.source_block_size,
            index_chunk_rows=args.index_chunk_rows,
            overwrite=args.overwrite,
        )
        summaries.append(summary)
        if args.verify_samples > 0:
            verify_index_dataset(
                out_h5,
                n_samples=args.verify_samples,
                seed=args.seed + {"train": 0, "val": 1, "test": 2}[split],
            )

    config = {
        "task": "fixed-window U-Net-ConvLSTM single-target flood inundation prediction",
        "model_abbreviation": "FW-UC",
        "description": (
            "Each main-window time step is treated as an independent sample. "
            "The W rainfall fields are consumed sequentially by ConvLSTM. Hidden and cell "
            "states are updated inside each local window and reset between windows."
        ),
        "scientific_controls": {
            "same_event_split_as_es_uc": True,
            "same_rainfall_defined_main_window_as_es_uc": True,
            "same_spatial_patches_as_es_uc": True,
            "same_normalization_as_es_uc": True,
            "same_topographic_fields_as_es_uc": True,
            "test_set_not_used_for_preprocessing_statistics": True,
            "future_rainfall_prohibited": True,
            "padding_in_main_experiment": False,
            "recurrent_state_within_window": True,
            "recurrent_state_across_windows": False,
            "state_reset_before_every_sample": True,
        },
        "source_data_dir": normalize_path(args.source_data_dir),
        "output_dir": normalize_path(args.output_dir),
        "temporal_design": {
            **asdict(design),
            "target_step_indices_zero_based": list(design.target_step_indices_zero_based),
            "rain_step_indices_zero_based": [
                list(row) for row in design.rain_step_indices_zero_based
            ],
        },
        "source_info": [asdict(info) for info in infos],
        "split_event_ids": split_event_ids,
        "split_summaries": summaries,
        "expected_training_read": {
            "rain": "source/input[source_sample_index, rain_step_indices, :, :, :] -> [W,1,H,W]",
            "target": "source/target[source_sample_index, target_step_index, :, :, :] -> [1,H,W]",
            "target_valid_mask": "source/target_valid_mask[source_sample_index, target_step_index, :, :, :]",
            "region_mask": "source/region_mask_patch[source_sample_index]",
            "topography": "crop global/dem, global/hand, global/flow_acc using source sample row_start/col_start",
        },
    }

    config_path = os.path.join(args.output_dir, "fwuc_dataset_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    summary_path = os.path.join(args.output_dir, "fwuc_split_summary.csv")
    pd.DataFrame(summaries).to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 92)
    print("FW-UC index dataset generation completed")
    print("=" * 92)
    for row in summaries:
        print(
            f"{row['split']:>5}: source patches={row['source_event_patch_samples']}, "
            f"FW-UC samples={row['fwuc_samples']}, index size={row['file_size_mb']:.2f} MB"
        )
    print(f"Configuration: {config_path}")
    print(f"Summary      : {summary_path}")
    return config


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build an efficient index-based fixed-window U-Net-ConvLSTM dataset from "
            "the strict event-sequence HDF5 dataset."
        )
    )
    parser.add_argument(
        "--source_data_dir",
        type=str,
        required=True,
        help="Directory containing train/train_data.h5, val/val_data.h5, test/test_data.h5.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--window_hours",
        type=int,
        required=True,
        help="Length W of the local rainfall sequence fed sequentially to ConvLSTM.",
    )
    parser.add_argument(
        "--alignment",
        type=str,
        required=True,
        choices=["end_at_target", "before_target"],
        help=(
            "end_at_target: Rain[t-W+1:t] -> Flood[t], matching ES-UC's causal cutoff; "
            "before_target: Rain[t-W:t-1] -> Flood[t]."
        ),
    )
    parser.add_argument("--compression", type=str, required=True, choices=["lzf", "gzip", "none"])
    parser.add_argument("--compression_opts", type=int, required=True)
    parser.add_argument(
        "--source_block_size",
        type=int,
        required=True,
        help="Number of source event-patch samples processed per block.",
    )
    parser.add_argument(
        "--index_chunk_rows",
        type=int,
        required=True,
        help="HDF5 chunk rows for the lightweight index arrays.",
    )
    parser.add_argument(
        "--verify_samples",
        type=int,
        required=True,
        help="Random assembled samples checked per split after index generation; 0 disables.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.window_hours <= 0:
        raise ValueError("--window_hours must be > 0")
    if args.source_block_size <= 0 or args.index_chunk_rows <= 0:
        raise ValueError("Block and chunk sizes must be positive")
    build_all_splits(args)


if __name__ == "__main__":
    main()
