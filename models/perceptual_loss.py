"""Light VGG-based perceptual loss for sharper sketch→RGB training (ImageNet-normalized)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGPerceptualLoss(nn.Module):
    """L1 on early VGG16 features (frozen). Expects RGB in [0, 1]."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from torchvision import models

        try:
            w = models.VGG16_Weights.IMAGENET1K_V1
            vgg = models.vgg16(weights=w).features
        except (AttributeError, TypeError):
            vgg = models.vgg16(pretrained=True).features
        self.net = nn.Sequential(*list(vgg.children())[:16]).to(device)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self.net(self._norm(pred)), self.net(self._norm(target)))
