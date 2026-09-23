from __future__ import annotations

import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_VALID_NORM_TYPES = {"group", "batch", "instance", "none"}

def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    num_channels = int(num_channels)
    requested_groups = int(requested_groups)

    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}.")
    if requested_groups <= 0:
        raise ValueError(
            f"group_norm_groups must be positive, got {requested_groups}."
        )

    upper = min(num_channels, requested_groups)
    for groups in range(upper, 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


def make_norm2d(
    num_channels: int,
    norm_type: str = "group",
    group_norm_groups: int = 8,
) -> nn.Module:
    norm_type = str(norm_type).lower()
    if norm_type not in _VALID_NORM_TYPES:
        raise ValueError(
            f"Unsupported norm_type={norm_type!r}. "
            f"Expected one of {sorted(_VALID_NORM_TYPES)}."
        )

    if norm_type == "group":
        groups = _resolve_group_count(num_channels, group_norm_groups)
        return nn.GroupNorm(
            num_groups=groups,
            num_channels=num_channels,
            eps=1e-5,
            affine=True,
        )

    if norm_type == "batch":
        return nn.BatchNorm2d(
            num_features=num_channels,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=True,
        )

    if norm_type == "instance":
        return nn.InstanceNorm2d(
            num_features=num_channels,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=False,
        )

    return nn.Identity()


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()

        norm_type = str(norm_type).lower()
        if norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type={norm_type!r}. "
                f"Expected one of {sorted(_VALID_NORM_TYPES)}."
            )

        conv_bias = norm_type == "none"

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=conv_bias,
            ),
            make_norm2d(out_channels, norm_type, group_norm_groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=conv_bias,
            ),
            make_norm2d(out_channels, norm_type, group_norm_groups),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()
        self.conv = DoubleConv(
            in_channels,
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        feat = self.conv(x)
        down = self.pool(feat)
        return feat, down


class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class RefinementBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()
        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(
                "RefinementBlock expects decoder and skip features at the same "
                f"spatial resolution, got {tuple(x.shape[-2:])} and "
                f"{tuple(skip.shape[-2:])}."
            )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FusionBlock(nn.Module):

    def __init__(
        self,
        in_channels_a: int,
        in_channels_b: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()
        self.fuse = DoubleConv(
            in_channels_a + in_channels_b,
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([a, b], dim=1))

class ConvLSTMCell(nn.Module):

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size should be odd to preserve spatial dimensions, got {kernel_size}."
            )

        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.bias = bool(bias)

        self.conv = nn.Conv2d(
            in_channels=self.input_channels + self.hidden_channels,
            out_channels=4 * self.hidden_channels,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ):
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, chunks=4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c

    def init_hidden(
        self,
        batch_size: int,
        spatial_size,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ):
        height, width = spatial_size
        h = torch.zeros(
            batch_size,
            self.hidden_channels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
        c = torch.zeros_like(h)
        return h, c

class UNetRainConvLSTMTopoSequence(nn.Module):
    def __init__(
        self,
        rain_input_channels: int = 1,
        topo_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        norm_type: str = "group",
        group_norm_groups: int = 8,
        final_activation: str = "sigmoid",
        init_output_bias: float = -5.0,
        rain_lstm_hidden: int = 16,
        init_hidden_from_topo: bool = True,
        use_batchnorm: Optional[bool] = None,
    ):
        super().__init__()

        if use_batchnorm is not None:
            warnings.warn(
                "'use_batchnorm' is deprecated in model_eventseq_groupnorm.py. "
                "Use norm_type='batch' or norm_type='none' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            norm_type = "batch" if bool(use_batchnorm) else "none"

        norm_type = str(norm_type).lower()
        if norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type={norm_type!r}. "
                f"Expected one of {sorted(_VALID_NORM_TYPES)}."
            )

        if rain_input_channels != 1:
            raise ValueError(
                "This sequence model expects one rainfall channel per time step. "
                "Use rain_input_channels=1 for rain_seq [B,T,1,H,W]."
            )
        if topo_channels <= 0 or out_channels <= 0:
            raise ValueError("topo_channels and out_channels must be positive.")
        if base_channels <= 0 or rain_lstm_hidden <= 0:
            raise ValueError("base_channels and rain_lstm_hidden must be positive.")
        if final_activation not in {"sigmoid", "relu", "softplus", "none"}:
            raise ValueError(
                "final_activation must be one of "
                "{'sigmoid', 'relu', 'softplus', 'none'}."
            )

        self.rain_input_channels = int(rain_input_channels)
        self.topo_channels = int(topo_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.final_activation = str(final_activation)
        self.rain_lstm_hidden = int(rain_lstm_hidden)
        self.init_hidden_from_topo = bool(init_hidden_from_topo)
        self.norm_type = norm_type
        self.group_norm_groups = int(group_norm_groups)

        self.rainfall_state_cell = ConvLSTMCell(
            input_channels=self.rain_input_channels,
            hidden_channels=self.rain_lstm_hidden,
            kernel_size=3,
            bias=True,
        )

        if self.init_hidden_from_topo:
            self.topo_to_h0 = nn.Sequential(
                DoubleConv(
                    self.topo_channels,
                    self.rain_lstm_hidden,
                    norm_type=self.norm_type,
                    group_norm_groups=self.group_norm_groups,
                ),
                nn.Conv2d(
                    self.rain_lstm_hidden,
                    self.rain_lstm_hidden,
                    kernel_size=1,
                ),
            )
            self.topo_to_c0 = nn.Sequential(
                DoubleConv(
                    self.topo_channels,
                    self.rain_lstm_hidden,
                    norm_type=self.norm_type,
                    group_norm_groups=self.group_norm_groups,
                ),
                nn.Conv2d(
                    self.rain_lstm_hidden,
                    self.rain_lstm_hidden,
                    kernel_size=1,
                ),
            )
        else:
            self.topo_to_h0 = None
            self.topo_to_c0 = None

        self.state_stem = DoubleConv(
            self.rain_lstm_hidden,
            self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_stem = DoubleConv(
            self.topo_channels,
            self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.state_encoder_level2 = DownBlock(
            self.base_channels,
            self.base_channels * 2,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.state_encoder_level3 = DownBlock(
            self.base_channels * 2,
            self.base_channels * 4,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.state_bottleneck = DoubleConv(
            self.base_channels * 4,
            self.base_channels * 8,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )

        self.topo_encoder_level2 = DownBlock(
            self.base_channels,
            self.base_channels * 2,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_encoder_level3 = DownBlock(
            self.base_channels * 2,
            self.base_channels * 4,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_bottleneck = DoubleConv(
            self.base_channels * 4,
            self.base_channels * 8,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.fusion_level1 = FusionBlock(
            self.base_channels,
            self.base_channels,
            self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_level2 = FusionBlock(
            self.base_channels * 2,
            self.base_channels * 2,
            self.base_channels * 2,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_level3 = FusionBlock(
            self.base_channels * 4,
            self.base_channels * 4,
            self.base_channels * 4,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_bottleneck = FusionBlock(
            self.base_channels * 8,
            self.base_channels * 8,
            self.base_channels * 8,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.decoder_up_level3 = UpBlock(
            self.base_channels * 8,
            self.base_channels * 4,
            self.base_channels * 4,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.decoder_up_level2 = UpBlock(
            self.base_channels * 4,
            self.base_channels * 2,
            self.base_channels * 2,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.decoder_refine_level1 = RefinementBlock(
            self.base_channels * 2,
            self.base_channels,
            self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )

        self.out_conv = nn.Conv2d(
            in_channels=self.base_channels,
            out_channels=self.out_channels,
            kernel_size=1,
        )

        self._init_weights(init_output_bias=float(init_output_bias))


    def _init_weights(self, init_output_bias: float):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

            elif isinstance(
                module,
                (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d),
            ):
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        if self.out_conv.bias is not None:
            nn.init.constant_(self.out_conv.bias, init_output_bias)

    def _init_recurrent_state(self, topo: torch.Tensor):
        batch_size, _, height, width = topo.shape

        if self.init_hidden_from_topo:
            h = torch.tanh(self.topo_to_h0(topo))
            c = torch.tanh(self.topo_to_c0(topo))
        else:
            h, c = self.rainfall_state_cell.init_hidden(
                batch_size=batch_size,
                spatial_size=(height, width),
                device=topo.device,
                dtype=topo.dtype,
            )
        return h, c


    def _encode_static_topography(self, topo: torch.Tensor):
        topo_feature_level1 = self.topo_stem(topo)
        topo_feature_level2, topo_encoded = self.topo_encoder_level2(
            topo_feature_level1
        )
        topo_feature_level3, topo_encoded = self.topo_encoder_level3(
            topo_encoded
        )
        topo_bottleneck = self.topo_bottleneck(topo_encoded)
        return (
            topo_feature_level1,
            topo_feature_level2,
            topo_feature_level3,
            topo_bottleneck,
        )


    def _predict_one_step(self, h: torch.Tensor, topo_features):
        (
            topo_feature_level1,
            topo_feature_level2,
            topo_feature_level3,
            topo_bottleneck,
        ) = topo_features

        state_feature_level1 = self.state_stem(h)
        fused_feature_level1 = self.fusion_level1(
            state_feature_level1,
            topo_feature_level1,
        )

        state_feature_level2, state_encoded = self.state_encoder_level2(
            state_feature_level1
        )
        fused_feature_level2 = self.fusion_level2(
            state_feature_level2,
            topo_feature_level2,
        )

        state_feature_level3, state_encoded = self.state_encoder_level3(
            state_encoded
        )
        fused_feature_level3 = self.fusion_level3(
            state_feature_level3,
            topo_feature_level3,
        )

        state_bottleneck = self.state_bottleneck(state_encoded)
        fused_bottleneck = self.fusion_bottleneck(
            state_bottleneck,
            topo_bottleneck,
        )

        x = self.decoder_up_level3(
            fused_bottleneck,
            fused_feature_level3,
        )
        x = self.decoder_up_level2(
            x,
            fused_feature_level2,
        )
        x = self.decoder_refine_level1(
            x,
            fused_feature_level1,
        )

        out = self.out_conv(x)

        if self.final_activation == "sigmoid":
            out = torch.sigmoid(out)
        elif self.final_activation == "relu":
            out = F.relu(out)
        elif self.final_activation == "softplus":
            out = F.softplus(out)
        elif self.final_activation == "none":
            pass
        else:
            # Protected by __init__, retained as a defensive runtime check.
            raise RuntimeError(
                f"Unsupported final_activation: {self.final_activation}"
            )

        return out


    def forward(
        self,
        rain_seq: torch.Tensor,
        topo: torch.Tensor,
        sequence_valid_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):

        if rain_seq.dim() == 4:
            rain_seq = rain_seq.unsqueeze(2)

        if rain_seq.dim() != 5:
            raise ValueError(
                "Expected rain_seq [B,T,1,H,W] or [B,T,H,W], "
                f"got {tuple(rain_seq.shape)}."
            )
        if topo.dim() != 4:
            raise ValueError(
                "Expected topo [B,C_topo,H,W], "
                f"got {tuple(topo.shape)}."
            )

        batch_size, seq_len, rain_channels, height, width = rain_seq.shape

        if rain_channels != self.rain_input_channels:
            raise ValueError(
                f"Expected rain channels={self.rain_input_channels}, "
                f"got {rain_channels}."
            )
        if topo.shape[0] != batch_size or topo.shape[-2:] != (height, width):
            raise ValueError(
                f"topo shape {tuple(topo.shape)} is incompatible with "
                f"rain_seq shape {tuple(rain_seq.shape)}."
            )
        if topo.shape[1] != self.topo_channels:
            raise ValueError(
                f"Expected topo_channels={self.topo_channels}, "
                f"got {topo.shape[1]}."
            )

        if sequence_valid_mask is not None:
            if sequence_valid_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected sequence_valid_mask shape {(batch_size, seq_len)}, "
                    f"got {tuple(sequence_valid_mask.shape)}."
                )
            sequence_valid_mask = sequence_valid_mask.to(
                device=rain_seq.device,
                dtype=rain_seq.dtype,
            )

        topo_features = self._encode_static_topography(topo)
        h, c = self._init_recurrent_state(topo)

        outputs = []
        for time_idx in range(seq_len):
            rain_t = rain_seq[:, time_idx]
            h_new, c_new = self.rainfall_state_cell(rain_t, h, c)

            if sequence_valid_mask is not None:
                valid_t = sequence_valid_mask[:, time_idx].view(
                    batch_size, 1, 1, 1
                )
                h = valid_t * h_new + (1.0 - valid_t) * h
                c = valid_t * c_new + (1.0 - valid_t) * c
            else:
                h, c = h_new, c_new

            pred_t = self._predict_one_step(h, topo_features)

            if sequence_valid_mask is not None:
                pred_t = pred_t * sequence_valid_mask[:, time_idx].view(
                    batch_size, 1, 1, 1
                )

            outputs.append(pred_t)

        pred_seq = torch.stack(outputs, dim=1)

        if return_dict:
            return {
                "pred_seq": pred_seq,
                "last_hidden": h,
                "last_cell": c,
            }

        return pred_seq

    def normalization_summary(self) -> dict:
        return {
            "norm_type": self.norm_type,
            "group_norm_groups_requested": self.group_norm_groups,
            "group_norm_layers": sum(
                isinstance(m, nn.GroupNorm) for m in self.modules()
            ),
            "batch_norm_layers": sum(
                isinstance(m, nn.BatchNorm2d) for m in self.modules()
            ),
            "instance_norm_layers": sum(
                isinstance(m, nn.InstanceNorm2d) for m in self.modules()
            ),
        }
