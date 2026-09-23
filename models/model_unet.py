from __future__ import annotations

import warnings
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. Normalization utilities
#    Intentionally consistent with the ES-UC implementation.
# =========================================================
_VALID_NORM_TYPES = {"group", "batch", "instance", "none"}


def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    """Return the largest valid GroupNorm group count <= requested_groups."""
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
        rain_channels: int,
        topo_channels: int,
        out_channels: int,
        norm_type: str = "group",
        group_norm_groups: int = 8,
    ):
        super().__init__()
        self.fuse = DoubleConv(
            rain_channels + topo_channels,
            out_channels,
            norm_type=norm_type,
            group_norm_groups=group_norm_groups,
        )

    def forward(
        self,
        rain_feature: torch.Tensor,
        topo_feature: torch.Tensor,
    ) -> torch.Tensor:
        if rain_feature.shape[0] != topo_feature.shape[0]:
            raise ValueError(
                "Rainfall and topographic feature batches do not match: "
                f"{rain_feature.shape[0]} vs {topo_feature.shape[0]}."
            )
        if rain_feature.shape[-2:] != topo_feature.shape[-2:]:
            raise ValueError(
                "Rainfall and topographic feature spatial sizes do not match: "
                f"{tuple(rain_feature.shape[-2:])} vs "
                f"{tuple(topo_feature.shape[-2:])}."
            )
        return self.fuse(torch.cat([rain_feature, topo_feature], dim=1))


class StackedWindowUNetTopo(nn.Module):

    def __init__(
        self,
        rain_window_channels: int = 6,
        topo_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        norm_type: str = "group",
        group_norm_groups: int = 8,
        final_activation: str = "sigmoid",
        init_output_bias: float = -5.0,
        use_batchnorm: Optional[bool] = None,
    ):
        super().__init__()

        if use_batchnorm is not None:
            warnings.warn(
                "'use_batchnorm' is deprecated. Use norm_type='batch' or "
                "norm_type='none' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            norm_type = "batch" if bool(use_batchnorm) else "none"

        norm_type = str(norm_type).lower()
        final_activation = str(final_activation).lower()

        if norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"Unsupported norm_type={norm_type!r}. "
                f"Expected one of {sorted(_VALID_NORM_TYPES)}."
            )
        if final_activation not in {"sigmoid", "relu", "softplus", "none"}:
            raise ValueError(
                "final_activation must be one of "
                "{'sigmoid', 'relu', 'softplus', 'none'}."
            )
        if rain_window_channels <= 0:
            raise ValueError("rain_window_channels must be positive.")
        if topo_channels <= 0:
            raise ValueError("topo_channels must be positive.")
        if out_channels <= 0:
            raise ValueError("out_channels must be positive.")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")
        if group_norm_groups <= 0:
            raise ValueError("group_norm_groups must be positive.")

        self.rain_window_channels = int(rain_window_channels)
        self.topo_channels = int(topo_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.norm_type = norm_type
        self.group_norm_groups = int(group_norm_groups)
        self.final_activation = final_activation
        self.init_output_bias = float(init_output_bias)

        self.rain_stem = DoubleConv(
            self.rain_window_channels,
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

        self.rain_encoder_level2 = DownBlock(
            self.base_channels,
            self.base_channels * 2,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.rain_encoder_level3 = DownBlock(
            self.base_channels * 2,
            self.base_channels * 4,
            norm_type=self.norm_type,
            group_norm_groups=self.group_norm_groups,
        )
        self.rain_bottleneck = DoubleConv(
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

        self._init_weights(init_output_bias=self.init_output_bias)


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

    def _encode_rain_window(self, rain_window: torch.Tensor):
        rain_feature_level1 = self.rain_stem(rain_window)
        rain_feature_level2, rain_encoded = self.rain_encoder_level2(
            rain_feature_level1
        )
        rain_feature_level3, rain_encoded = self.rain_encoder_level3(
            rain_encoded
        )
        rain_bottleneck = self.rain_bottleneck(rain_encoded)
        return (
            rain_feature_level1,
            rain_feature_level2,
            rain_feature_level3,
            rain_bottleneck,
        )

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

    def _apply_output_activation(self, out: torch.Tensor) -> torch.Tensor:
        if self.final_activation == "sigmoid":
            return torch.sigmoid(out)
        if self.final_activation == "relu":
            return F.relu(out)
        if self.final_activation == "softplus":
            return F.softplus(out)
        if self.final_activation == "none":
            return out
        raise RuntimeError(
            f"Unsupported final_activation: {self.final_activation}"
        )


    def forward(
        self,
        rain_window: torch.Tensor,
        topo: torch.Tensor,
        return_dict: bool = False,
    ):

        if rain_window.dim() == 5:
            if rain_window.shape[2] != 1:
                raise ValueError(
                    "5-D rain_window must have shape [B,K,1,H,W], "
                    f"got {tuple(rain_window.shape)}."
                )
            rain_window = rain_window.squeeze(2)

        if rain_window.dim() != 4:
            raise ValueError(
                "Expected rain_window [B,K,H,W] or [B,K,1,H,W], "
                f"got {tuple(rain_window.shape)}."
            )
        if topo.dim() != 4:
            raise ValueError(
                "Expected topo [B,C_topo,H,W], "
                f"got {tuple(topo.shape)}."
            )

        batch_size, rain_channels, height, width = rain_window.shape

        if rain_channels != self.rain_window_channels:
            raise ValueError(
                f"Expected {self.rain_window_channels} stacked rainfall "
                f"channels, got {rain_channels}."
            )
        if topo.shape[0] != batch_size:
            raise ValueError(
                f"Rain and topo batch sizes differ: {batch_size} vs "
                f"{topo.shape[0]}."
            )
        if topo.shape[1] != self.topo_channels:
            raise ValueError(
                f"Expected topo_channels={self.topo_channels}, "
                f"got {topo.shape[1]}."
            )
        if topo.shape[-2:] != (height, width):
            raise ValueError(
                f"Topo spatial shape {tuple(topo.shape[-2:])} is incompatible "
                f"with rain shape {(height, width)}."
            )

        (
            rain_feature_level1,
            rain_feature_level2,
            rain_feature_level3,
            rain_bottleneck,
        ) = self._encode_rain_window(rain_window)
        (
            topo_feature_level1,
            topo_feature_level2,
            topo_feature_level3,
            topo_bottleneck,
        ) = self._encode_static_topography(topo)

        fused_feature_level1 = self.fusion_level1(
            rain_feature_level1,
            topo_feature_level1,
        )
        fused_feature_level2 = self.fusion_level2(
            rain_feature_level2,
            topo_feature_level2,
        )
        fused_feature_level3 = self.fusion_level3(
            rain_feature_level3,
            topo_feature_level3,
        )
        fused_bottleneck = self.fusion_bottleneck(
            rain_bottleneck,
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
        prediction = self._apply_output_activation(logits)

        if return_dict:
            return {
                "prediction": prediction,
                "logits": logits,
                "fused_features": {
                    "level1": fused_feature_level1,
                    "level2": fused_feature_level2,
                    "level3": fused_feature_level3,
                    "bottleneck": fused_bottleneck,
                },
            }

        return prediction

    def normalization_summary(self) -> Dict[str, Any]:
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

    def architecture_summary(self) -> Dict[str, Any]:
        return {
            "model": self.__class__.__name__,
            "temporal_representation": (
                f"{self.rain_window_channels} recent rainfall fields stacked "
                "as independent channels"
            ),
            "recurrent_state": False,
            "previous_flood_input": False,
            "rain_window_channels": self.rain_window_channels,
            "topo_channels": self.topo_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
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
            "final_activation": self.final_activation,
            "parameter_count": sum(p.numel() for p in self.parameters()),
            "trainable_parameter_count": sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
        }

