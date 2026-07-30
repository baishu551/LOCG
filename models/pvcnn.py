"""
PVCNN (Point-Voxel CNN) 纯 PyTorch 实现
修复版本：使用 AdaGN 在每层注入条件

参考:
- https://github.com/mit-han-lab/pvcnn
- Diffusion Point Cloud 论文
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class Voxelization(nn.Module):
    """
    将点云特征体素化到规则网格
    使用 scatter 操作实现平均池化
    """
    def __init__(self, resolution, normalize=True, eps=1e-8):
        super().__init__()
        self.r = int(resolution)
        self.normalize = normalize
        self.eps = eps

    def forward(self, features, coords):
        """
        features: (B, C, N) 点特征
        coords: (B, 3, N) 点坐标
        返回: (B, C, R, R, R) 体素特征, (B, 3, N) 归一化坐标
        """
        B, C, N = features.shape

        # 归一化坐标到 [0, 1]
        coords = coords.detach()
        norm_coords = coords - coords.mean(dim=2, keepdim=True)

        if self.normalize:
            # 归一化到单位球
            max_norm = norm_coords.norm(dim=1, keepdim=True).max(dim=2, keepdim=True).values
            norm_coords = norm_coords / (max_norm * 2.0 + self.eps) + 0.5
        else:
            norm_coords = (norm_coords + 1) / 2.0

        # 映射到体素索引
        norm_coords = torch.clamp(norm_coords * self.r, 0, self.r - 1)
        vox_coords = torch.round(norm_coords).long()  # (B, 3, N)

        # 体素化：使用 scatter 实现平均池化
        # 计算线性索引
        vox_idx = vox_coords[:, 0] * (self.r * self.r) + \
                  vox_coords[:, 1] * self.r + \
                  vox_coords[:, 2]  # (B, N)

        # 初始化体素网格
        voxels = torch.zeros(B, C, self.r ** 3, device=features.device, dtype=features.dtype)
        counts = torch.zeros(B, 1, self.r ** 3, device=features.device, dtype=features.dtype)

        # scatter add
        vox_idx_expand = vox_idx.unsqueeze(1).expand(-1, C, -1)  # (B, C, N)
        voxels.scatter_add_(2, vox_idx_expand, features)
        counts.scatter_add_(2, vox_idx.unsqueeze(1), torch.ones_like(features[:, :1]))

        # 平均
        voxels = voxels / (counts + self.eps)

        # reshape to 3D grid
        voxels = voxels.view(B, C, self.r, self.r, self.r)

        return voxels, norm_coords


def trilinear_devoxelize(voxel_features, coords, resolution):
    """
    使用 F.grid_sample 实现三线性插值反体素化

    voxel_features: (B, C, R, R, R) 体素特征
    coords: (B, 3, N) 归一化坐标 [0, R-1]
    resolution: int 体素分辨率

    返回: (B, C, N) 点特征
    """
    B, C, R, _, _ = voxel_features.shape
    N = coords.shape[2]

    # grid_sample 需要坐标在 [-1, 1] 范围
    # coords 当前在 [0, R-1]，需要转换
    grid_coords = (coords * 2 + 1.0) / resolution - 1.0  # (B, 3, N)

    # grid_sample 需要 (B, D, H, W, 3) 格式的 grid
    # 我们有 N 个点，reshape 为 (B, 1, 1, N, 3)
    grid_coords = grid_coords.permute(0, 2, 1)  # (B, N, 3)
    grid_coords = grid_coords.view(B, 1, 1, N, 3)

    # grid_sample 的坐标顺序是 (x, y, z) 对应 (W, H, D)
    # 但我们的体素是 (D, H, W)，需要翻转
    grid_coords = torch.flip(grid_coords, dims=[-1])

    # 三线性插值
    point_features = F.grid_sample(
        voxel_features,
        grid_coords,
        mode='bilinear',  # 5D 输入时自动使用 trilinear
        padding_mode='border',
        align_corners=False
    )

    # (B, C, 1, 1, N) -> (B, C, N)
    point_features = point_features.view(B, C, N)

    return point_features


class AdaGN(nn.Module):
    """
    Adaptive Group Normalization
    用条件向量调制 GroupNorm 的 scale 和 shift

    这是条件扩散模型的标准做法 (ADM, DiT 等)
    """
    def __init__(self, num_channels, cond_dim, num_groups=32):
        super().__init__()
        self.num_groups = min(num_groups, num_channels)
        self.gn = nn.GroupNorm(self.num_groups, num_channels, affine=False)

        # 从条件向量生成 scale 和 shift
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, num_channels * 2)
        )

        # [修复] 使用小随机值初始化，而非零初始化
        # 这确保条件信息从一开始就有影响，梯度可以正常流动
        nn.init.normal_(self.proj[-1].weight, std=0.02)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, cond):
        """
        x: (B, C, ...) 特征
        cond: (B, cond_dim) 条件向量
        """
        # GroupNorm
        h = self.gn(x)

        # 生成 scale 和 shift
        params = self.proj(cond)  # (B, C*2)

        # 根据输入维度调整 reshape
        if x.dim() == 3:  # (B, C, N) - 点特征
            scale, shift = params.chunk(2, dim=1)
            scale = scale.unsqueeze(2)  # (B, C, 1)
            shift = shift.unsqueeze(2)
        elif x.dim() == 5:  # (B, C, D, H, W) - 体素特征
            scale, shift = params.chunk(2, dim=1)
            scale = scale.view(scale.shape[0], scale.shape[1], 1, 1, 1)
            shift = shift.view(shift.shape[0], shift.shape[1], 1, 1, 1)
        else:
            raise ValueError(f"Unsupported input dimension: {x.dim()}")

        return h * (1 + scale) + shift


class SharedMLP(nn.Module):
    """逐点 MLP with optional AdaGN"""
    def __init__(self, in_channels, out_channels, cond_dim=None, bn=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 1)
        self.use_adagn = cond_dim is not None

        if self.use_adagn:
            self.norm = AdaGN(out_channels, cond_dim)
        else:
            self.norm = nn.BatchNorm1d(out_channels) if bn else nn.Identity()

        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x, cond=None):
        x = self.conv(x)
        if self.use_adagn:
            x = self.norm(x, cond)
        else:
            x = self.norm(x)
        return self.act(x)


class SE3d(nn.Module):
    """3D Squeeze-and-Excitation 模块"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, _, _, _ = x.shape
        y = x.view(B, C, -1).mean(dim=2)
        y = self.fc(y).view(B, C, 1, 1, 1)
        return x * y


class ConditionalPVConv(nn.Module):
    """
    条件化的 Point-Voxel 卷积模块
    使用 AdaGN 在体素和点分支都注入条件
    """
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, resolution=32,
                 with_se=False, normalize=True):
        super().__init__()
        self.resolution = resolution

        # 体素化
        self.voxelization = Voxelization(resolution, normalize=normalize)

        # 体素分支: 3D 卷积 with AdaGN
        self.voxel_conv1 = nn.Conv3d(in_channels, out_channels, kernel_size,
                                     stride=1, padding=kernel_size // 2)
        self.voxel_norm1 = AdaGN(out_channels, cond_dim, num_groups=min(8, out_channels))

        self.voxel_conv2 = nn.Conv3d(out_channels, out_channels, kernel_size,
                                     stride=1, padding=kernel_size // 2)
        self.voxel_norm2 = AdaGN(out_channels, cond_dim, num_groups=min(8, out_channels))

        self.act = nn.LeakyReLU(0.1, inplace=True)

        if with_se:
            self.se = SE3d(out_channels)
        else:
            self.se = None

        # 点分支: 逐点 MLP with AdaGN
        self.point_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.point_norm = AdaGN(out_channels, cond_dim)

    def forward(self, inputs, cond):
        """
        inputs: (features, coords)
            features: (B, C, N) 点特征
            coords: (B, 3, N) 点坐标
        cond: (B, cond_dim) 条件向量
        返回: (features, coords)
        """
        features, coords = inputs

        # 体素化
        voxel_features, norm_coords = self.voxelization(features, coords)

        # 体素卷积 with AdaGN
        voxel_features = self.voxel_conv1(voxel_features)
        voxel_features = self.voxel_norm1(voxel_features, cond)
        voxel_features = self.act(voxel_features)

        voxel_features = self.voxel_conv2(voxel_features)
        voxel_features = self.voxel_norm2(voxel_features, cond)
        voxel_features = self.act(voxel_features)

        if self.se is not None:
            voxel_features = self.se(voxel_features)

        # 反体素化
        voxel_features = trilinear_devoxelize(voxel_features, norm_coords, self.resolution)

        # 点特征 with AdaGN
        point_features = self.point_conv(features)
        point_features = self.point_norm(point_features, cond)
        point_features = self.act(point_features)

        # 融合
        fused_features = voxel_features + point_features

        return fused_features, coords


class PVCNNDecoder(nn.Module):
    """
    PVCNN 解码器 - 修复版
    在每一层都注入条件信息 (使用 AdaGN)
    """
    def __init__(self, context_dim=256, hidden_dim=512, out_dim=3):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 时间嵌入 (使用正弦编码 + MLP)
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Context 投影
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 多尺度条件化 PVConv 解码
        # 每一层都接收条件向量
        self.pv1 = ConditionalPVConv(3, 64, cond_dim=hidden_dim, resolution=32)
        self.pv2 = ConditionalPVConv(64, 128, cond_dim=hidden_dim, resolution=16)
        self.pv3 = ConditionalPVConv(128, 256, cond_dim=hidden_dim, resolution=8)
        self.pv4 = ConditionalPVConv(256, 512, cond_dim=hidden_dim, resolution=4)

        # 解码头 with AdaGN
        self.head_conv1 = nn.Conv1d(512, 256, 1)
        self.head_norm1 = AdaGN(256, hidden_dim)

        self.head_conv2 = nn.Conv1d(256, 128, 1)
        self.head_norm2 = AdaGN(128, hidden_dim)

        self.head_conv3 = nn.Conv1d(128, out_dim, 1)

        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x, t, context):
        """
        x: (B, N, 3) 噪声点
        t: (B,) 时间
        context: (B, context_dim) 条件向量
        返回: (B, N, 3) 速度场
        """
        B, N, _ = x.shape

        # 时间嵌入
        t_emb = self.time_embed(t)  # (B, hidden_dim)

        # Context 嵌入
        ctx_emb = self.context_proj(context)  # (B, hidden_dim)

        # 组合条件
        cond = t_emb + ctx_emb  # (B, hidden_dim)

        # 转换坐标格式
        coords_t = x.transpose(1, 2)  # (B, 3, N)
        features = coords_t.clone()

        # 每层都接收条件
        features, _ = self.pv1((features, coords_t), cond)  # (B, 64, N)
        features, _ = self.pv2((features, coords_t), cond)  # (B, 128, N)
        features, _ = self.pv3((features, coords_t), cond)  # (B, 256, N)
        features, _ = self.pv4((features, coords_t), cond)  # (B, 512, N)

        # 输出头 with AdaGN
        out = self.head_conv1(features)
        out = self.head_norm1(out, cond)
        out = self.act(out)

        out = self.head_conv2(out)
        out = self.head_norm2(out, cond)
        out = self.act(out)

        out = self.head_conv3(out)  # (B, 3, N)
        out = out.transpose(1, 2)  # (B, N, 3)

        return out


class SinusoidalPosEmb(nn.Module):
    """正弦位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


# 保留原始类用于向后兼容
class PVConv(nn.Module):
    """
    原始 Point-Voxel 卷积模块 (无条件)
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, resolution=32,
                 with_se=False, normalize=True):
        super().__init__()
        self.resolution = resolution
        self.voxelization = Voxelization(resolution, normalize=normalize)

        self.voxel_layers = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size,
                     stride=1, padding=kernel_size // 2),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size,
                     stride=1, padding=kernel_size // 2),
            nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        if with_se:
            self.voxel_layers = nn.Sequential(
                self.voxel_layers,
                SE3d(out_channels)
            )

        self.point_features = SharedMLP(in_channels, out_channels)

    def forward(self, inputs):
        features, coords = inputs
        voxel_features, norm_coords = self.voxelization(features, coords)
        voxel_features = self.voxel_layers(voxel_features)
        voxel_features = trilinear_devoxelize(voxel_features, norm_coords, self.resolution)
        point_features = self.point_features(features)
        fused_features = voxel_features + point_features
        return fused_features, coords


# 测试代码
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 测试新的条件化 PVConv
    print("Testing ConditionalPVConv...")
    B, N, C = 2, 1024, 32
    features = torch.randn(B, C, N).to(device)
    coords = torch.randn(B, 3, N).to(device)
    cond = torch.randn(B, 512).to(device)

    pvconv = ConditionalPVConv(C, 64, cond_dim=512, resolution=16).to(device)
    out_feat, out_coords = pvconv((features, coords), cond)
    print(f"  Input: {features.shape}, Cond: {cond.shape}, Output: {out_feat.shape}")

    # 测试条件敏感性
    print("\nTesting condition sensitivity...")
    cond2 = torch.randn(B, 512).to(device) * 5
    out_feat2, _ = pvconv((features, coords), cond2)
    diff = (out_feat - out_feat2).abs().mean().item()
    print(f"  Output diff with different cond: {diff:.6f}")

    # 测试 Decoder
    print("\nTesting PVCNNDecoder...")
    B, N = 2, 2048
    x = torch.randn(B, N, 3).to(device)
    t = torch.rand(B).to(device) * np.pi / 2
    context = torch.randn(B, 256).to(device)

    decoder = PVCNNDecoder(context_dim=256).to(device)
    out = decoder(x, t, context)
    print(f"  Input: x={x.shape}, t={t.shape}, context={context.shape}")
    print(f"  Output: {out.shape}")

    # 测试条件敏感性
    context2 = torch.randn(B, 256).to(device) * 5
    out2 = decoder(x, t, context2)
    diff = (out - out2).abs().mean().item()
    print(f"  Output diff with different context: {diff:.6f}")

    t2 = torch.full((B,), np.pi/2, device=device)
    out3 = decoder(x, t2, context)
    diff_t = (out - out3).abs().mean().item()
    print(f"  Output diff with different t: {diff_t:.6f}")

    # 测试梯度
    loss = out.sum()
    loss.backward()
    print("  Gradient check passed!")
