import torch
import torch.nn.functional as F
from torch import nn


class PointNetEncoder(nn.Module):
    def __init__(self, zdim, input_dim=3, h0_dim=0):
        super().__init__()
        self.zdim = zdim
        self.h0_dim = h0_dim
        self.conv1 = nn.Conv1d(input_dim, 128, 1)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, 512, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(512)

        # Mapping to [c], cmean
        self.fc1_m = nn.Linear(512, 256)
        self.fc2_m = nn.Linear(256, 128)
        self.fc3_m = nn.Linear(128, zdim)
        self.fc_bn1_m = nn.BatchNorm1d(256)
        self.fc_bn2_m = nn.BatchNorm1d(128)

        # Mapping to [c], cmean
        self.fc1_v = nn.Linear(512, 256)
        self.fc2_v = nn.Linear(256, 128)
        self.fc3_v = nn.Linear(128, zdim)
        self.fc_bn1_v = nn.BatchNorm1d(256)
        self.fc_bn2_v = nn.BatchNorm1d(128)

        # Per-point latent h0 projection (LION-style, Stage 1 only)
        if h0_dim > 0:
            self.h0_proj = nn.Linear(512, h0_dim * 2)
            nn.init.zeros_(self.h0_proj.weight)
            nn.init.zeros_(self.h0_proj.bias)

    def forward(self, x, return_h0=False):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.bn4(self.conv4(x))  # (B, 512, N)

        # Save per-point features before MaxPool
        if return_h0 and self.h0_dim > 0:
            per_point_feat = x.transpose(1, 2)  # (B, N, 512)

        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 512)

        m = F.relu(self.fc_bn1_m(self.fc1_m(x)))
        m = F.relu(self.fc_bn2_m(self.fc2_m(m)))
        m = self.fc3_m(m)
        v = F.relu(self.fc_bn1_v(self.fc1_v(x)))
        v = F.relu(self.fc_bn2_v(self.fc2_v(v)))
        v = self.fc3_v(v)

        if return_h0 and self.h0_dim > 0:
            h0_params = self.h0_proj(per_point_feat)  # (B, N, h0_dim*2)
            h0_mu, h0_logvar = h0_params.chunk(2, dim=-1)
            return m, v, h0_mu, h0_logvar

        # Returns both mean and logvariance, just ignore the latter in deteministic cases.
        return m, v
