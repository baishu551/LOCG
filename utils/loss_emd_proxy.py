"""Sliced Wasserstein distance loss for 3D point clouds."""

import torch
import torch.nn as nn


class SWDLoss(nn.Module):
    """Compare point clouds through random one-dimensional projections."""

    def __init__(self, num_projections: int = 64, p: int = 2):
        super().__init__()
        self.num_projections = num_projections
        self.p = p

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        point_dim = x.shape[-1]
        directions = torch.randn(
            point_dim,
            self.num_projections,
            device=x.device,
            dtype=x.dtype,
        )
        directions = directions / directions.norm(dim=0, keepdim=True)

        projected_x = torch.matmul(x, directions).sort(dim=1).values
        projected_y = torch.matmul(y, directions).sort(dim=1).values
        difference = (projected_x - projected_y).abs()

        if self.p == 1:
            return difference.mean()
        if self.p == 2:
            return difference.square().mean()
        return difference.pow(self.p).mean()
