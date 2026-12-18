"""Frozen ImageNet-pretrained ResNet backbone for RGB image observations."""

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet101_Weights,
    ResNet152_Weights,
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
)


DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_AGGREGATIONS = {"concat", "mean"}
IMAGE_CHANNELS = 3

BACKBONES = {
    "resnet18": {
        "ctor": resnet18,
        "weights_enum": ResNet18_Weights,
        "out_dim": 512,
    },
    "resnet34": {
        "ctor": resnet34,
        "weights_enum": ResNet34_Weights,
        "out_dim": 512,
    },
    "resnet50": {
        "ctor": resnet50,
        "weights_enum": ResNet50_Weights,
        "out_dim": 2048,
    },
    "resnet101": {
        "ctor": resnet101,
        "weights_enum": ResNet101_Weights,
        "out_dim": 2048,
    },
    "resnet152": {
        "ctor": resnet152,
        "weights_enum": ResNet152_Weights,
        "out_dim": 2048,
    },
}


def check_image_space(obs_raw_space) -> None:
    """Check that every observation mode is an RGB image of shape ``[3, H, W]``.

    Args:
        obs_raw_space: Mapping from observation mode to Gym space.

    Raises:
        ValueError: If an observation mode is not a 3-channel image.
    """
    for obs_name in obs_raw_space:
        obs_shape = obs_raw_space[obs_name].shape
        if len(obs_shape) != 3 or obs_shape[0] != IMAGE_CHANNELS:
            raise ValueError(
                f"Backbone expects RGB image observations with shape [3,H,W], got {obs_name}: {obs_shape}"
            )


def build_default_backbone(obs_raw_space, scales: Iterable[float] = (0.5,)) -> "Backbone":
    """Build the default frozen ResNet-18 backbone for RGB image observations.

    Args:
        obs_raw_space: Mapping from observation mode to Gym space.
        scales: Image scales at which features are computed and averaged.

    Returns:
        Backbone that encodes a dictionary of image observations.
    """
    check_image_space(obs_raw_space)
    return Backbone(scales=scales)


class FrozenResnetPyramid(nn.Module):
    """Frozen ResNet that encodes RGB images at one or more scales.

    Inputs are ``[B, 3, H, W]`` images in ``[0, 1]``. They are normalized
    with the ImageNet statistics, resized to each scale, encoded by the
    convolutional layers of the ResNet, average-pooled to
    ``feature_map_size``, and aggregated across scales.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        scales: Iterable[float] = (1.0, 0.5),
        feature_map_size: tuple[int, int] = (1, 1),
        agg: str = "mean",
    ):
        """Initialize the backbone.

        Args:
            backbone_name: Key of :data:`BACKBONES`, e.g. ``"resnet18"``.
            pretrained: Whether to load the default torchvision weights.
            scales: Resize factors applied to the input image.
            feature_map_size: Output size of the average pooling.
            agg: ``"mean"`` to average or ``"concat"`` to concatenate the
                features of the scales.
        """
        super().__init__()

        scales = tuple(scales)
        if not scales:
            raise ValueError("Need at least one scale")
        if agg not in VALID_AGGREGATIONS:
            raise ValueError(f"agg must be one of {sorted(VALID_AGGREGATIONS)}, got {agg!r}")
        if backbone_name not in BACKBONES:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. Supported: {list(BACKBONES.keys())}"
            )

        backbone_spec = BACKBONES[backbone_name]
        weights = backbone_spec["weights_enum"].DEFAULT if pretrained else None
        model = backbone_spec["ctor"](weights=weights)

        self.scales = scales
        self.agg = agg
        self.backbone_name = backbone_name
        self.feature_map_size = tuple(feature_map_size)
        self.base_dim = backbone_spec["out_dim"]

        self.backbone = nn.Sequential(*list(model.children())[:-2])
        self._freeze_backbone()

        self.avg_pool = nn.AdaptiveAvgPool2d(self.feature_map_size)

        if weights is not None and hasattr(weights, "meta"):
            mean = weights.meta.get("mean", list(DEFAULT_IMAGENET_MEAN))
            std = weights.meta.get("std", list(DEFAULT_IMAGENET_STD))
        else:
            mean = list(DEFAULT_IMAGENET_MEAN)
            std = list(DEFAULT_IMAGENET_STD)

        self.register_buffer("mean", torch.tensor(mean).view(1, IMAGE_CHANNELS, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, IMAGE_CHANNELS, 1, 1))

        pooled_spatial_dim = int(np.prod(self.feature_map_size))
        if self.agg == "concat":
            self.out_dim = self.base_dim * len(self.scales) * pooled_spatial_dim
        else:
            self.out_dim = self.base_dim * pooled_spatial_dim

    def _freeze_backbone(self) -> None:
        """Disable gradients and put the ResNet in inference mode."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

    def _validate_input(self, x: torch.Tensor) -> None:
        """Check that ``x`` is a ``[B, 3, H, W]`` batch with values in ``[0, 1]``."""
        if x.dim() != 4 or x.size(1) != IMAGE_CHANNELS:
            raise ValueError(f"Input must be [B,{IMAGE_CHANNELS},H,W], got {tuple(x.shape)}")
        if x.min() < 0.0 or x.max() > 1.0:
            raise ValueError(f"Input must be in [0,1], got min {x.min()}, max {x.max()}")

    def _encode_single_scale(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize, encode, and pool one image batch into ``[B, D]`` features."""
        x = (x - self.mean) / self.std
        features = self.backbone(x)
        features = self.avg_pool(features)
        return features.flatten(1)

    def _resize_for_scale(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """Resize an image batch by ``scale`` with bilinear interpolation."""
        if scale == 1.0:
            return x

        _, _, height, width = x.shape
        return F.interpolate(
            x,
            size=(max(1, int(round(height * scale))), max(1, int(round(width * scale)))),
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a ``[B, 3, H, W]`` image batch into ``[B, out_dim]`` features."""
        self._validate_input(x)

        features = []
        for scale in self.scales:
            scaled_x = self._resize_for_scale(x, scale)
            features.append(self._encode_single_scale(scaled_x))

        if self.agg == "concat":
            return torch.cat(features, dim=1)
        return torch.stack(features, dim=0).mean(dim=0)

    def train(self, mode: bool = True):
        """Set the module mode while keeping the frozen ResNet in inference mode.

        Args:
            mode: Whether to set training mode.

        Returns:
            This module.
        """
        super().train(mode)
        # Keep BatchNorm and the other backbone layers in inference mode even
        # when the outer module is switched to train mode.
        self.backbone.eval()
        return self


class Backbone(nn.Module):
    """Encode a dictionary of RGB image observations and concatenate the features."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        scales: Iterable[float] = (1.0,),
        feature_map_size: tuple[int, int] = (1, 1),
        normalized_image: bool = False,
        agg: str = "mean",
    ):
        """Initialize the backbone.

        Args:
            backbone_name: Key of :data:`BACKBONES`, e.g. ``"resnet18"``.
            scales: Resize factors applied to each image.
            feature_map_size: Output size of the average pooling.
            normalized_image: Whether images are already in ``[0, 1]``; if not,
                they are divided by 255.
            agg: ``"mean"`` or ``"concat"`` aggregation across scales.
        """
        super().__init__()

        self.normalized_image = normalized_image
        self.backbone = FrozenResnetPyramid(
            backbone_name=backbone_name,
            pretrained=True,
            scales=scales,
            feature_map_size=feature_map_size,
            agg=agg,
        )

    def _prepare_image(self, name: str, image: torch.Tensor) -> torch.Tensor:
        """Scale an image batch to ``[0, 1]`` and check its shape and range."""
        if not self.normalized_image:
            # Most image observations arrive as uint8-like tensors in [0, 255].
            image = image / 255.0

        if image.dim() != 4 or image.size(1) != IMAGE_CHANNELS:
            raise ValueError(
                f"Input '{name}' must be [B,{IMAGE_CHANNELS},H,W], got {tuple(image.shape)}"
            )
        if image.min() < 0.0 or image.max() > 1.0:
            raise ValueError(
                f"Input '{name}' must be in [0,1], got min {image.min()}, max {image.max()}"
            )
        return image

    def forward(self, obs_raw: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode each image observation and concatenate the features.

        Args:
            obs_raw: Mapping from observation mode to a ``[B, 3, H, W]`` batch.

        Returns:
            Feature tensor of shape ``[B, out_dim * len(obs_raw)]``.
        """
        features = []
        for name, image in obs_raw.items():
            features.append(self.backbone(self._prepare_image(name, image)))
        return torch.cat(features, dim=1)

    @property
    def out_dim(self) -> int:
        """Feature dimension of one image observation."""
        return self.backbone.out_dim
