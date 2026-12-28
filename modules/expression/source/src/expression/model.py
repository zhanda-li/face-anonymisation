"""Convolutional models for 48x48 FER-2013 images."""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    efficientnet_b0,
    resnet18,
    resnet34,
)

from common.labels import LABELS


def convolution_block(
    input_channels: int,
    output_channels: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


class FERSmallCNN(nn.Module):
    """A compact CNN designed for low-resolution grayscale faces."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            convolution_block(1, 32),
            convolution_block(32, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
            convolution_block(64, 64),
            convolution_block(64, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),
            convolution_block(128, 128),
            convolution_block(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


class SqueezeExcitation(nn.Module):
    """Re-weight channels using global context."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * self.gate(self.pool(inputs))


class SEResidualBlock(nn.Module):
    """Residual block with channel attention for low-resolution faces."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            SqueezeExcitation(output_channels),
        )
        if stride != 1 or input_channels != output_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(inputs) + self.shortcut(inputs))


class FERSEResNet(nn.Module):
    """Small residual network with squeeze-and-excitation attention."""

    def __init__(self, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            convolution_block(1, 32),
            convolution_block(32, 32),
            nn.MaxPool2d(2),
        )
        self.features = nn.Sequential(
            SEResidualBlock(32, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
            SEResidualBlock(64, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),
            SEResidualBlock(128, 128),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(self.stem(inputs)))


class FERResNet18(nn.Module):
    """ImageNet ResNet18 adapted for three-channel upsampled FER images."""

    def __init__(self, dropout: float = 0.25, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)


class FERResNet34(nn.Module):
    """ImageNet ResNet34，使用更高容量提供不同误差模式。"""

    def __init__(self, dropout: float = 0.30, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        self.backbone = resnet34(weights=weights)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs)


class FEREfficientNetB0(nn.Module):
    """ImageNet EfficientNet-B0 adapted for upsampled grayscale FER images."""

    def __init__(self, dropout: float = 0.25, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(1280, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


class FERHSEMotionB0(nn.Module):
    """FER 专用 EfficientNet-B0，默认输出项目规范的七类表情。"""

    def __init__(self, dropout: float = 0.30) -> None:
        super().__init__()
        # 使用 timm 0.9.* 构造与 HSEmotion checkpoint 完全一致的主干命名。
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, len(LABELS)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(inputs).mean(dim=(-2, -1))
        return self.classifier(features)


def load_hsemotion_backbone(
    model: FERHSEMotionB0,
    checkpoint_path: Path,
) -> dict[str, list[str]]:
    """加载 HSEmotion 主干并丢弃 AffectNet 的八类分类头。"""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    source_state = (
        checkpoint.state_dict()
        if isinstance(checkpoint, nn.Module)
        else checkpoint
    )
    backbone_state = {
        key: value
        for key, value in source_state.items()
        if not key.startswith("classifier.")
    }
    incompatible = model.backbone.load_state_dict(backbone_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected HSEmotion backbone keys: {incompatible.unexpected_keys}"
        )
    if incompatible.missing_keys:
        raise RuntimeError(
            f"Missing HSEmotion backbone keys: {incompatible.missing_keys}"
        )
    return {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def build_model(
    name: str = "fer_small_cnn",
    dropout: float = 0.3,
    *,
    pretrained: bool = False,
) -> nn.Module:
    if name == "fer_small_cnn":
        return FERSmallCNN(dropout=dropout)
    if name == "fer_se_resnet":
        return FERSEResNet(dropout=dropout)
    if name == "fer_resnet18_pretrained":
        return FERResNet18(dropout=dropout, pretrained=pretrained)
    if name == "fer_resnet34_pretrained":
        return FERResNet34(dropout=dropout, pretrained=pretrained)
    if name == "fer_efficientnet_b0":
        return FEREfficientNetB0(dropout=dropout, pretrained=pretrained)
    if name == "fer_hsemotion_b0":
        return FERHSEMotionB0(dropout=dropout)
    raise ValueError(f"Unknown expression model: {name}")
