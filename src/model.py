from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    efficientnet_b0,
    mobilenet_v3_small,
    resnet18,
    resnet34,
)


# Legacy scaling used by the initial checkpoint.
PARAM_SCALES = torch.tensor(
    [0.5, 0.5, 0.5, 0.05, 0.05, 15.0, 15.0],
    dtype=torch.float32,
)

# Dataset statistics for code_experiments/data/params.npy.
# Order: [k1, k2, k3, p1, p2, tilt_x, tilt_y].
PARAM_MEAN = torch.tensor(
    [-0.155099, -0.037508, -0.018534, 0.000273, 0.000504, 0.253872, -0.206189],
    dtype=torch.float32,
)

PARAM_STD = torch.tensor(
    [0.261615, 0.064977, 0.032361, 0.028859, 0.029081, 8.654998, 8.629706],
    dtype=torch.float32,
)


def normalize_params(params: torch.Tensor, mode: str = "scale") -> torch.Tensor:
    if mode == "standard":
        return (params - PARAM_MEAN.to(params.device)) / PARAM_STD.to(params.device)
    if mode == "scale":
        return params / PARAM_SCALES.to(params.device)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def denormalize_params(params_norm: torch.Tensor, mode: str = "scale") -> torch.Tensor:
    if mode == "standard":
        return params_norm * PARAM_STD.to(params_norm.device) + PARAM_MEAN.to(params_norm.device)
    if mode == "scale":
        return params_norm * PARAM_SCALES.to(params_norm.device)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def _make_backbone(backbone_name: str, pretrained: bool):
    backbone_name = backbone_name.lower()
    if backbone_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        return model, model.fc.in_features
    if backbone_name == "resnet34":
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        model = resnet34(weights=weights)
        return model, model.fc.in_features
    if backbone_name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        return model, model.classifier[0].in_features
    if backbone_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        return model, model.classifier[-1].in_features
    raise ValueError(f"Unsupported backbone: {backbone_name}")


class DistortionRegressor(nn.Module):
    """CNN regressor for 7 geometric distortion parameters."""

    N_PARAMS = 7

    def __init__(
        self,
        pretrained: bool = True,
        dropout: float = 0.3,
        hidden_dim: int = 256,
        freeze_backbone: bool = False,
        backbone_name: str = "resnet18",
        multi_head: bool = False,
        bounded_output: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.multi_head = multi_head
        self.bounded_output = bounded_output

        backbone, in_features = _make_backbone(backbone_name, pretrained)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.flatten = nn.Flatten()

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if multi_head:
            self.shared = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            head_hidden = max(32, hidden_dim // 2)
            self.head_k = self._make_head(hidden_dim, head_hidden, 3, dropout / 2)
            self.head_p = self._make_head(hidden_dim, head_hidden, 2, dropout / 2)
            self.head_tilt = self._make_head(hidden_dim, head_hidden, 2, dropout / 2)
        else:
            layers: list[nn.Module] = [
                nn.Flatten(),
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, max(32, hidden_dim // 2)),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2),
                nn.Linear(max(32, hidden_dim // 2), self.N_PARAMS),
            ]
            if bounded_output:
                layers.append(nn.Tanh())
            self.regressor = nn.Sequential(*layers)

    def _make_head(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        ]
        if self.bounded_output:
            layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.multi_head:
            shared = self.shared(self.flatten(features))
            return torch.cat(
                [self.head_k(shared), self.head_p(shared), self.head_tilt(shared)],
                dim=1,
            )
        return self.regressor(features)

    def predict_physical(self, x: torch.Tensor, norm_mode: str = "scale") -> torch.Tensor:
        return denormalize_params(self.forward(x), norm_mode)

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True


class DistortionLoss(nn.Module):
    """Weighted regression loss in normalized parameter space."""

    def __init__(self, loss_type: str = "mse") -> None:
        super().__init__()
        if loss_type not in {"mse", "smooth_l1"}:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        self.loss_type = loss_type
        weights = torch.tensor([1.8, 1.4, 1.2, 0.9, 0.9, 1.4, 1.4], dtype=torch.float32)
        self.register_buffer("weights", weights / weights.sum() * len(weights))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "smooth_l1":
            diff = nn.functional.smooth_l1_loss(pred, target, reduction="none")
        else:
            diff = (pred - target) ** 2
        return (diff * self.weights.to(pred.device)).mean()


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {"total": total, "trainable": trainable}


def get_image_transform(img_size: int = 512, augment: bool = False):
    from torchvision import transforms

    ops: list = [
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
    ]

    if augment:
        ops += [
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(ops)
