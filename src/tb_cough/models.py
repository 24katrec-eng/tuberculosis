from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def squash(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    norm_sq = (x * x).sum(dim=dim, keepdim=True)
    return (norm_sq / (1.0 + norm_sq)) * x / torch.sqrt(norm_sq + 1e-8)


class CapsuleClassifier(nn.Module):
    """Compact dynamic-routing capsule classifier over log-mel spectrograms."""
    def __init__(self, num_classes: int = 2, dropout: float = 0.25, routing_iters: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.primary = nn.Conv2d(64, 8 * 8, 3, padding=1)
        self.num_classes, self.routing_iters = num_classes, routing_iters
        self.in_caps, self.in_dim, self.out_dim = 8 * 8 * 8, 8, 16
        self.transform = nn.Parameter(torch.randn(1, self.in_caps, num_classes, self.out_dim, self.in_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(num_classes * self.out_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        b = x.shape[0]
        u = self.primary(x).view(b, 8, 8, 8, 8).permute(0, 2, 3, 1, 4).reshape(b, self.in_caps, self.in_dim)
        u = squash(u)
        u_hat = torch.einsum("bid,bijod->bijo", u, self.transform.expand(b, -1, -1, -1, -1))
        logits = x.new_zeros((b, self.in_caps, self.num_classes))
        for iteration in range(self.routing_iters):
            coupling = logits.softmax(dim=-1)
            v = squash((coupling.unsqueeze(-1) * u_hat).sum(dim=1))
            if iteration + 1 < self.routing_iters:
                logits = logits + (u_hat * v.unsqueeze(1)).sum(dim=-1)
        return self.head(self.dropout(v.flatten(1)))


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(128, num_classes))
    def forward(self, x): return self.net(x)


class RGBWrapper(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, x): return self.model(x.repeat(1, 3, 1, 1))


def build_model(name: str, num_classes: int, dropout: float = 0.25) -> nn.Module:
    name = name.lower()
    if name in {"capsnet", "capsnet_fcnn"}: return CapsuleClassifier(num_classes, dropout)
    if name == "cnn": return SmallCNN(num_classes, dropout)
    if name in {"vgg16", "resnet50"}:
        from torchvision import models
        if name == "vgg16":
            m = models.vgg16(weights=None)
            m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
        else:
            m = models.resnet50(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        return RGBWrapper(m)
    raise ValueError(f"Unknown model {name!r}. Choose cnn, vgg16, resnet50, or capsnet.")
