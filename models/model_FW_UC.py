from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Normalization utilities
# =============================================================================

_VALID_NORM_TYPES = {"group", "batch", "instance", "none"}
_VALID_OUTPUT_ACTIVATIONS = {"sigmoid", "relu", "softplus", "none"}


def _resolve_group_count(
    num_channels: int,
    requested_groups: int,
) -> int:

    num_channels = int(num_channels)
    requested_groups = int(requested_groups)

    if num_channels <= 0:
        raise ValueError(
            f"num_channels must be positive, got {num_channels}."
        )
    if requested_groups <= 0:
        raise ValueError(
            "group_norm_groups must be positive, "
            f"got {requested_groups}."
        )

    upper = min(
        num_channels,
        requested_groups,
    )
    for groups in range(
        upper,
        0,
        -1,
    ):
        if num_channels % groups == 0:
            return groups

    return 1


def make_norm2d(
    num_channels: int,
    norm_type: str = "group",
    group_norm_groups: int = 8,
) -> nn.Module:
    norm_type = str(
        norm_type
    ).strip().lower()

    if norm_type not in _VALID_NORM_TYPES:
        raise ValueError(
            f"Unsupported norm_type={norm_type!r}. "
            f"Expected one of {sorted(_VALID_NORM_TYPES)}."
        )

    if norm_type == "group":
        groups = _resolve_group_count(
            num_channels=num_channels,
            requested_groups=group_norm_groups,
        )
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

        norm_type = str(
            norm_type
        ).strip().lower()
        if norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type={norm_type!r}."
            )

        conv_bias = norm_type == "none"

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=conv_bias,
            ),
            make_norm2d(
                num_channels=out_channels,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=conv_bias,
            ),
            make_norm2d(
                num_channels=out_channels,
                norm_type=norm_type,
                group_norm_groups=group_norm_groups,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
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
            in_channels=in_channels,
            out_channels=out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self.conv(x)
        downsampled = self.pool(feature)
        return feature, downsampled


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
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv(
            in_channels=(
                out_channels
                + skip_channels
            ),
            out_channels=out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat(
            [x, skip],
            dim=1,
        )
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
            in_channels=(
                in_channels
                + skip_channels
            ),
            out_channels=out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(
                "RefinementBlock expects decoder and skip features at the same "
                f"spatial resolution, got {tuple(x.shape[-2:])} and "
                f"{tuple(skip.shape[-2:])}."
            )

        x = torch.cat(
            [x, skip],
            dim=1,
        )
        return self.conv(x)


class FusionBlock(nn.Module):

    def __init__(
        self,
        state_channels: int,
        topo_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()

        self.fuse = DoubleConv(
            in_channels=(
                state_channels
                + topo_channels
            ),
            out_channels=out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(
        self,
        state_feature: torch.Tensor,
        topo_feature: torch.Tensor,
    ) -> torch.Tensor:
        if (
            state_feature.shape[0]
            != topo_feature.shape[0]
        ):
            raise ValueError(
                "State and topographic feature batch sizes differ: "
                f"{state_feature.shape[0]} vs {topo_feature.shape[0]}."
            )

        if (
            state_feature.shape[-2:]
            != topo_feature.shape[-2:]
        ):
            raise ValueError(
                "State and topographic feature spatial sizes differ: "
                f"{tuple(state_feature.shape[-2:])} vs "
                f"{tuple(topo_feature.shape[-2:])}."
            )

        return self.fuse(
            torch.cat(
                [state_feature, topo_feature],
                dim=1,
            )
        )


class ConvLSTMCell(nn.Module):

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ):
        super().__init__()

        input_channels = int(
            input_channels
        )
        hidden_channels = int(
            hidden_channels
        )
        kernel_size = int(
            kernel_size
        )

        if input_channels <= 0:
            raise ValueError(
                "input_channels must be positive."
            )
        if hidden_channels <= 0:
            raise ValueError(
                "hidden_channels must be positive."
            )
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be a positive odd integer."
            )

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.bias = bool(bias)

        self.conv = nn.Conv2d(
            in_channels=(
                self.input_channels
                + self.hidden_channels
            ),
            out_channels=(
                4
                * self.hidden_channels
            ),
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError(
                f"ConvLSTM input must be [B,C,H,W], got {tuple(x.shape)}."
            )

        if (
            h_prev.shape != c_prev.shape
        ):
            raise ValueError(
                "Previous hidden and cell states must have identical shapes."
            )

        combined = torch.cat(
            [x, h_prev],
            dim=1,
        )
        gates = self.conv(combined)
        input_gate, forget_gate, output_gate, candidate = torch.chunk(
            gates,
            chunks=4,
            dim=1,
        )

        input_gate = torch.sigmoid(
            input_gate
        )
        forget_gate = torch.sigmoid(
            forget_gate
        )
        output_gate = torch.sigmoid(
            output_gate
        )
        candidate = torch.tanh(
            candidate
        )

        cell = (
            forget_gate
            * c_prev
            + input_gate
            * candidate
        )
        hidden = (
            output_gate
            * torch.tanh(cell)
        )
        return hidden, cell

    def init_hidden(
        self,
        batch_size: int,
        spatial_size: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        height, width = map(
            int,
            spatial_size,
        )

        hidden = torch.zeros(
            int(batch_size),
            self.hidden_channels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
        cell = torch.zeros_like(
            hidden
        )
        return hidden, cell


class FixedWindowUNetConvLSTM(nn.Module):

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
        window_steps: int = 6,
        use_batchnorm: Optional[bool] = None,
    ):
        super().__init__()

        if use_batchnorm is not None:
            warnings.warn(
                "'use_batchnorm' is deprecated. Use norm_type='batch' "
                "or norm_type='none' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            norm_type = (
                "batch"
                if bool(use_batchnorm)
                else "none"
            )

        norm_type = str(
            norm_type
        ).strip().lower()
        final_activation = str(
            final_activation
        ).strip().lower()

        if norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type={norm_type!r}. "
                f"Expected one of {sorted(_VALID_NORM_TYPES)}."
            )
        if final_activation not in _VALID_OUTPUT_ACTIVATIONS:
            raise ValueError(
                "final_activation must be one of "
                f"{sorted(_VALID_OUTPUT_ACTIVATIONS)}."
            )
        if int(rain_input_channels) != 1:
            raise ValueError(
                "FW-UC expects one rainfall channel at every recurrent step. "
                "Use rain_input_channels=1 with input [B,W,1,H,W]."
            )
        if int(topo_channels) <= 0:
            raise ValueError(
                "topo_channels must be positive."
            )
        if int(out_channels) <= 0:
            raise ValueError(
                "out_channels must be positive."
            )
        if int(base_channels) <= 0:
            raise ValueError(
                "base_channels must be positive."
            )
        if int(rain_lstm_hidden) <= 0:
            raise ValueError(
                "rain_lstm_hidden must be positive."
            )
        if int(window_steps) <= 0:
            raise ValueError(
                "window_steps must be positive."
            )
        if int(group_norm_groups) <= 0:
            raise ValueError(
                "group_norm_groups must be positive."
            )

        self.rain_input_channels = int(
            rain_input_channels
        )
        self.topo_channels = int(
            topo_channels
        )
        self.out_channels = int(
            out_channels
        )
        self.base_channels = int(
            base_channels
        )
        self.norm_type = norm_type
        self.group_norm_groups = int(
            group_norm_groups
        )
        self.final_activation = (
            final_activation
        )
        self.init_output_bias = float(
            init_output_bias
        )
        self.rain_lstm_hidden = int(
            rain_lstm_hidden
        )
        self.init_hidden_from_topo = bool(
            init_hidden_from_topo
        )
        self.window_steps = int(
            window_steps
        )


        self.rainfall_state_cell = ConvLSTMCell(
            input_channels=self.rain_input_channels,
            hidden_channels=self.rain_lstm_hidden,
            kernel_size=3,
            bias=True,
        )

        if self.init_hidden_from_topo:
            self.topo_to_h0 = nn.Sequential(
                DoubleConv(
                    in_channels=self.topo_channels,
                    out_channels=self.rain_lstm_hidden,
                    norm_type=self.norm_type,
                    group_norm_groups=self.group_norm_groups,
                ),
                nn.Conv2d(
                    in_channels=self.rain_lstm_hidden,
                    out_channels=self.rain_lstm_hidden,
                    kernel_size=1,
                ),
            )
            self.topo_to_c0 = nn.Sequential(
                DoubleConv(
                    in_channels=self.topo_channels,
                    out_channels=self.rain_lstm_hidden,
                    norm_type=self.norm_type,
                    group_norm_groups=self.group_norm_groups,
                ),
                nn.Conv2d(
                    in_channels=self.rain_lstm_hidden,
                    out_channels=self.rain_lstm_hidden,
                    kernel_size=1,
                ),
            )
        else:
            self.topo_to_h0 = None
            self.topo_to_c0 = None

        self.state_stem = DoubleConv(
            in_channels=self.rain_lstm_hidden,
            out_channels=self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_stem = DoubleConv(
            in_channels=self.topo_channels,
            out_channels=self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.state_encoder_level2 = DownBlock(
            in_channels=self.base_channels,
            out_channels=(
                self.base_channels
                * 2
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.state_encoder_level3 = DownBlock(
            in_channels=(
                self.base_channels
                * 2
            ),
            out_channels=(
                self.base_channels
                * 4
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.state_bottleneck = DoubleConv(
            in_channels=(
                self.base_channels
                * 4
            ),
            out_channels=(
                self.base_channels
                * 8
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.topo_encoder_level2 = DownBlock(
            in_channels=self.base_channels,
            out_channels=(
                self.base_channels
                * 2
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_encoder_level3 = DownBlock(
            in_channels=(
                self.base_channels
                * 2
            ),
            out_channels=(
                self.base_channels
                * 4
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.topo_bottleneck = DoubleConv(
            in_channels=(
                self.base_channels
                * 4
            ),
            out_channels=(
                self.base_channels
                * 8
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )


        self.fusion_level1 = FusionBlock(
            state_channels=self.base_channels,
            topo_channels=self.base_channels,
            out_channels=self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_level2 = FusionBlock(
            state_channels=(
                self.base_channels
                * 2
            ),
            topo_channels=(
                self.base_channels
                * 2
            ),
            out_channels=(
                self.base_channels
                * 2
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_level3 = FusionBlock(
            state_channels=(
                self.base_channels
                * 4
            ),
            topo_channels=(
                self.base_channels
                * 4
            ),
            out_channels=(
                self.base_channels
                * 4
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.fusion_bottleneck = FusionBlock(
            state_channels=(
                self.base_channels
                * 8
            ),
            topo_channels=(
                self.base_channels
                * 8
            ),
            out_channels=(
                self.base_channels
                * 8
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )

        self.decoder_up_level3 = UpBlock(
            in_channels=(
                self.base_channels
                * 8
            ),
            skip_channels=(
                self.base_channels
                * 4
            ),
            out_channels=(
                self.base_channels
                * 4
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.decoder_up_level2 = UpBlock(
            in_channels=(
                self.base_channels
                * 4
            ),
            skip_channels=(
                self.base_channels
                * 2
            ),
            out_channels=(
                self.base_channels
                * 2
            ),
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.decoder_refine_level1 = RefinementBlock(
            in_channels=(
                self.base_channels
                * 2
            ),
            skip_channels=self.base_channels,
            out_channels=self.base_channels,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )

        self.out_conv = nn.Conv2d(
            in_channels=self.base_channels,
            out_channels=self.out_channels,
            kernel_size=1,
        )

        self._initialize_weights()


    def _initialize_weights(
        self,
    ):
        for module in self.modules():
            if isinstance(
                module,
                (
                    nn.Conv2d,
                    nn.ConvTranspose2d,
                ),
            ):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(
                        module.bias,
                        0.0,
                    )

            elif isinstance(
                module,
                (
                    nn.BatchNorm2d,
                    nn.GroupNorm,
                    nn.InstanceNorm2d,
                ),
            ):
                if module.weight is not None:
                    nn.init.constant_(
                        module.weight,
                        1.0,
                    )
                if module.bias is not None:
                    nn.init.constant_(
                        module.bias,
                        0.0,
                    )

        if self.out_conv.bias is not None:
            nn.init.constant_(
                self.out_conv.bias,
                self.init_output_bias,
            )


    def _initialize_window_state(
        self,
        topo: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, _, height, width = (
            topo.shape
        )

        if self.init_hidden_from_topo:
            if (
                self.topo_to_h0 is None
                or self.topo_to_c0 is None
            ):
                raise RuntimeError(
                    "Topography state initializers are unavailable."
                )

            hidden = torch.tanh(
                self.topo_to_h0(topo)
            )
            cell = torch.tanh(
                self.topo_to_c0(topo)
            )
        else:
            hidden, cell = (
                self.rainfall_state_cell.init_hidden(
                    batch_size=batch_size,
                    spatial_size=(
                        height,
                        width,
                    ),
                    device=topo.device,
                    dtype=topo.dtype,
                )
            )

        return hidden, cell


    def _encode_static_topography(
        self,
        topo: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        topo_feature_level1 = self.topo_stem(
            topo
        )
        topo_feature_level2, topo_encoded = (
            self.topo_encoder_level2(
                topo_feature_level1
            )
        )
        topo_feature_level3, topo_encoded = (
            self.topo_encoder_level3(
                topo_encoded
            )
        )
        topo_bottleneck = self.topo_bottleneck(
            topo_encoded
        )

        return (
            topo_feature_level1,
            topo_feature_level2,
            topo_feature_level3,
            topo_bottleneck,
        )


    def _decode_final_state(
        self,
        hidden: torch.Tensor,
        topo_features: Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        (
            topo_feature_level1,
            topo_feature_level2,
            topo_feature_level3,
            topo_bottleneck,
        ) = topo_features

        state_feature_level1 = self.state_stem(
            hidden
        )
        fused_feature_level1 = self.fusion_level1(
            state_feature_level1,
            topo_feature_level1,
        )

        state_feature_level2, state_encoded = (
            self.state_encoder_level2(
                state_feature_level1
            )
        )
        fused_feature_level2 = self.fusion_level2(
            state_feature_level2,
            topo_feature_level2,
        )

        state_feature_level3, state_encoded = (
            self.state_encoder_level3(
                state_encoded
            )
        )
        fused_feature_level3 = self.fusion_level3(
            state_feature_level3,
            topo_feature_level3,
        )

        state_bottleneck = self.state_bottleneck(
            state_encoded
        )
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

        logits = self.out_conv(x)
        prediction = (
            self._apply_output_activation(
                logits
            )
        )
        return prediction, logits

    def _apply_output_activation(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.final_activation == "sigmoid":
            return torch.sigmoid(
                logits
            )
        if self.final_activation == "relu":
            return F.relu(
                logits
            )
        if self.final_activation == "softplus":
            return F.softplus(
                logits
            )
        if self.final_activation == "none":
            return logits

        raise RuntimeError(
            "Unsupported final_activation="
            f"{self.final_activation!r}."
        )


    def forward(
        self,
        rain_window: torch.Tensor,
        topo: torch.Tensor,
        sequence_valid_mask: Optional[
            torch.Tensor
        ] = None,
        return_dict: bool = False,
    ):

        if rain_window.dim() == 4:
            rain_window = (
                rain_window.unsqueeze(2)
            )

        if rain_window.dim() != 5:
            raise ValueError(
                "Expected rain_window [B,W,1,H,W] or [B,W,H,W], "
                f"got {tuple(rain_window.shape)}."
            )
        if topo.dim() != 4:
            raise ValueError(
                "Expected topo [B,C_topo,H,W], "
                f"got {tuple(topo.shape)}."
            )

        (
            batch_size,
            window_steps,
            rain_channels,
            height,
            width,
        ) = rain_window.shape

        if (
            window_steps
            != self.window_steps
        ):
            raise ValueError(
                "FW-UC fixed-window length mismatch: "
                f"model expects W={self.window_steps}, "
                f"input provides W={window_steps}."
            )
        if (
            rain_channels
            != self.rain_input_channels
        ):
            raise ValueError(
                f"Expected rain channels={self.rain_input_channels}, "
                f"got {rain_channels}."
            )
        if (
            topo.shape[0]
            != batch_size
        ):
            raise ValueError(
                "Rainfall and topography batch sizes differ: "
                f"{batch_size} vs {topo.shape[0]}."
            )
        if (
            topo.shape[1]
            != self.topo_channels
        ):
            raise ValueError(
                f"Expected topo_channels={self.topo_channels}, "
                f"got {topo.shape[1]}."
            )
        if (
            topo.shape[-2:]
            != (height, width)
        ):
            raise ValueError(
                "Topography and rainfall spatial sizes differ: "
                f"{tuple(topo.shape[-2:])} vs {(height, width)}."
            )

        if sequence_valid_mask is None:
            valid_mask = torch.ones(
                (
                    batch_size,
                    window_steps,
                ),
                device=rain_window.device,
                dtype=torch.bool,
            )
        else:
            if sequence_valid_mask.shape != (
                batch_size,
                window_steps,
            ):
                raise ValueError(
                    "Expected sequence_valid_mask shape "
                    f"{(batch_size, window_steps)}, "
                    f"got {tuple(sequence_valid_mask.shape)}."
                )

            valid_mask = (
                sequence_valid_mask.to(
                    device=rain_window.device,
                    dtype=torch.bool,
                )
            )

            if not torch.all(
                valid_mask.any(dim=1)
            ):
                bad_indices = torch.nonzero(
                    ~valid_mask.any(dim=1),
                    as_tuple=False,
                ).flatten().tolist()
                raise ValueError(
                    "Every FW-UC sample must contain at least one valid "
                    f"rainfall step; invalid batch rows={bad_indices}."
                )

        topo_features = (
            self._encode_static_topography(
                topo
            )
        )

        hidden, cell = (
            self._initialize_window_state(
                topo
            )
        )

        for time_index in range(
            window_steps
        ):
            rain_t = rain_window[
                :,
                time_index,
            ]

            hidden_new, cell_new = (
                self.rainfall_state_cell(
                    rain_t,
                    hidden,
                    cell,
                )
            )

            valid_t = valid_mask[
                :,
                time_index,
            ].view(
                batch_size,
                1,
                1,
                1,
            )

            hidden = torch.where(
                valid_t,
                hidden_new,
                hidden,
            )
            cell = torch.where(
                valid_t,
                cell_new,
                cell,
            )

        prediction, logits = (
            self._decode_final_state(
                hidden=hidden,
                topo_features=topo_features,
            )
        )

        if return_dict:
            return {
                "prediction": prediction,
                "logits": logits,
                "last_hidden": hidden,
                "last_cell": cell,
                "window_steps": window_steps,
                "state_reset_each_forward": True,
            }

        return prediction

    def normalization_summary(
        self,
    ) -> Dict[str, Any]:
        return {
            "norm_type": self.norm_type,
            "group_norm_groups_requested": (
                self.group_norm_groups
            ),
            "group_norm_layers": sum(
                isinstance(
                    module,
                    nn.GroupNorm,
                )
                for module in self.modules()
            ),
            "batch_norm_layers": sum(
                isinstance(
                    module,
                    nn.BatchNorm2d,
                )
                for module in self.modules()
            ),
            "instance_norm_layers": sum(
                isinstance(
                    module,
                    nn.InstanceNorm2d,
                )
                for module in self.modules()
            ),
        }

    def architecture_summary(
        self,
    ) -> Dict[str, Any]:
        return {
            "model_class": (
                self.__class__.__name__
            ),
            "model_abbreviation": "FW-UC",
            "task": (
                "fixed-window rainfall sequence plus static topography "
                "to one flood-depth map"
            ),
            "rain_input_channels": (
                self.rain_input_channels
            ),
            "window_steps": (
                self.window_steps
            ),
            "topo_channels": (
                self.topo_channels
            ),
            "out_channels": (
                self.out_channels
            ),
            "base_channels": (
                self.base_channels
            ),
            "rain_lstm_hidden": (
                self.rain_lstm_hidden
            ),
            "init_hidden_from_topo": (
                self.init_hidden_from_topo
            ),
            "norm_type": (
                self.norm_type
            ),
            "group_norm_groups_requested": (
                self.group_norm_groups
            ),
            "final_activation": (
                self.final_activation
            ),
            "init_output_bias": (
                self.init_output_bias
            ),
            "recurrent_state_within_window": True,
            "recurrent_state_across_windows": False,
            "state_reset_before_each_forward": True,
            "decode_intermediate_states": False,
            "decode_final_state_only": True,
            "previous_flood_input": False,
            "future_rainfall_input": False,
            "encoder_channel_hierarchy": [
                self.base_channels,
                self.base_channels * 2,
                self.base_channels * 4,
                self.base_channels * 8,
            ],
            "hierarchical_topographic_fusion": True,
            "encoder_pooling_operations_per_branch": 2,
            "decoder_upsampling_operations": 2,
            "full_resolution_refinement": True,
            "parameter_count": sum(
                parameter.numel()
                for parameter in self.parameters()
            ),
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }
