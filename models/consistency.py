import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, ModuleList
import numpy as np
import math

from .common import ConcatSquashLinear
from .pvcnn import PVCNNDecoder  # 使用 PVCNN 架构

# [新增] 导入 CUDA 版本的 Chamfer Distance
try:
    from evaluation.StructuralLosses.nn_distance import nn_distance, nn_distance_with_idx
except ImportError:
    print("Warning: Could not import CUDA version of nn_distance. Falling back to slow PyTorch implementation if needed (not implemented here).")
    pass



# =============================================================================
# 0. 辅助函数: Chamfer Loss (CUDA Accelerated)
# =============================================================================
def chamfer_distance_loss(x, y, reduction='mean'):
    """
    计算 Chamfer Distance Loss (使用 CUDA 扩展加速)
    x: (B, N, 3) 预测点云
    y: (B, M, 3) 真实点云
    """
    # 确保内存连续 (PVCNN 输出可能不连续)
    x = x.contiguous()
    y = y.contiguous()

    # nn_distance 返回 (dist1, dist2)
    # dist1: (B, N) - min dist from x to y (squared)
    # dist2: (B, M) - min dist from y to x (squared)
    dist1, dist2 = nn_distance(x, y)
    
    # (B, ) - Mean over points
    loss = torch.mean(dist1, dim=1) + torch.mean(dist2, dim=1)
    
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


# =============================================================================
# 0.1 辅助函数: Repulsion Loss (点密度均匀性约束)
# =============================================================================
def repulsion_loss(x, k=4, delta=0.12, reduction='mean', chunk_size=16):
    """
    K近邻排斥损失 - 惩罚点之间距离过近，促进均匀分布

    使用分块计算避免显存溢出 (原始实现对256 batch会OOM)

    对每个点的 K 个最近邻，如果距离小于阈值 delta，则施加惩罚。
    这有助于改善点云的点密度均匀性，从而提升 EMD 指标。

    Args:
        x: (B, N, 3) 点云
        k: 考虑的最近邻数量 (默认 4)
        delta: 排斥阈值 (默认 0.12，适用于 shape_unit 归一化)
        reduction: 'mean', 'sum', 或 'none'
        chunk_size: 分块大小 (默认 16，每次处理16个样本)

    Returns:
        排斥损失 (标量或 (B,) 向量)

    公式: L_rep = (1/N) * sum_i sum_j max(0, delta - d_ij)^2
          其中 j 是点 i 的 K 个最近邻
    """
    x = x.contiguous()
    batch_size, num_points, _ = x.shape
    device = x.device

    # 分块计算避免OOM
    rep_loss_all = []

    for start_idx in range(0, batch_size, chunk_size):
        end_idx = min(start_idx + chunk_size, batch_size)
        x_chunk = x[start_idx:end_idx]  # (chunk, N, 3)
        chunk_bs = x_chunk.shape[0]

        # 计算点对距离矩阵 (chunk, N, N)
        x_inner = torch.bmm(x_chunk, x_chunk.transpose(1, 2))  # (chunk, N, N)
        x_square = torch.sum(x_chunk ** 2, dim=-1, keepdim=True)  # (chunk, N, 1)
        dist_matrix = x_square - 2 * x_inner + x_square.transpose(1, 2)  # (chunk, N, N)
        dist_matrix = torch.clamp(dist_matrix, min=0.0)
        dist_matrix = torch.sqrt(dist_matrix + 1e-8)

        # 将对角线设为很大的值，排除自身
        diag_mask = torch.eye(num_points, device=device).unsqueeze(0).expand(chunk_bs, -1, -1)
        dist_matrix = dist_matrix + diag_mask * 1e6

        # 找 K 个最近邻的距离 (chunk, N, K)
        knn_dist, _ = torch.topk(dist_matrix, k, dim=-1, largest=False)

        # 计算排斥损失: max(0, delta - d)^2
        rep_loss_chunk = torch.clamp(delta - knn_dist, min=0.0) ** 2  # (chunk, N, K)

        # 对每个样本求平均
        rep_loss_per_sample = rep_loss_chunk.mean(dim=(1, 2))  # (chunk,)
        rep_loss_all.append(rep_loss_per_sample)

        # 释放中间变量
        del x_inner, x_square, dist_matrix, diag_mask, knn_dist, rep_loss_chunk

    # 合并所有chunk结果
    rep_loss_all = torch.cat(rep_loss_all, dim=0)  # (B,)

    if reduction == 'mean':
        return rep_loss_all.mean()
    elif reduction == 'sum':
        return rep_loss_all.sum()
    else:
        return rep_loss_all


# =============================================================================
# 0.2 Historical density-weighted Chamfer helper
# =============================================================================
def density_weighted_chamfer_distance(x, gt, alpha=1000, n_lambda=1, reduction='mean'):
    """
    Historical density-weighted Chamfer helper.

    参考: NeurIPS 2021 - Density-aware Chamfer Distance
    https://github.com/wutong16/Density_aware_Chamfer_Distance

    This helper is retained only for historical compatibility and is not used
    by the current FSCP paper objective.
    - 统计每个点被匹配的次数
    - 高频匹配 → 低权重 → 惩罚模式坍缩

    Args:
        x: (B, N, 3) 预测点云
        gt: (B, M, 3) 真实点云
        alpha: 指数衰减系数 (默认 1000)
        n_lambda: 密度惩罚指数 (默认 1)
        reduction: 'mean', 'sum', 或 'none'

    Returns:
        Density-weighted loss in [0, 1].
    """
    # 确保内存连续
    x = x.contiguous()
    gt = gt.contiguous()

    batch_size, n_x, _ = x.shape
    _, n_gt, _ = gt.shape
    device = x.device

    # 1. 计算最近邻距离和索引
    # dist1: (B, N) - x 到 gt 的最近邻距离 (squared)
    # idx1: (B, N) - x 中每个点在 gt 中的最近邻索引
    # dist2: (B, M) - gt 到 x 的最近邻距离 (squared)
    # idx2: (B, M) - gt 中每个点在 x 中的最近邻索引
    dist1, idx1, dist2, idx2 = nn_distance_with_idx(x, gt)

    # 2. 指数衰减距离
    exp_dist1 = torch.exp(-dist1 * alpha)  # (B, N)
    exp_dist2 = torch.exp(-dist2 * alpha)  # (B, M)

    # 3. 统计匹配频率，计算密度权重
    # count1: gt 中每个点被 x 中多少个点匹配
    count1 = torch.zeros(batch_size, n_gt, device=device)
    count1.scatter_add_(1, idx1.long(), torch.ones(batch_size, n_x, device=device))
    # 取 x 中每个点对应的 gt 点的匹配频率
    weight1 = count1.gather(1, idx1.long()).float().detach()  # (B, N)
    weight1 = (weight1 + 1e-6) ** (-n_lambda)  # 高频 → 低权重

    # count2: x 中每个点被 gt 中多少个点匹配
    count2 = torch.zeros(batch_size, n_x, device=device)
    count2.scatter_add_(1, idx2.long(), torch.ones(batch_size, n_gt, device=device))
    # 取 gt 中每个点对应的 x 点的匹配频率
    weight2 = count2.gather(1, idx2.long()).float().detach()  # (B, M)
    weight2 = (weight2 + 1e-6) ** (-n_lambda)  # 高频 → 低权重

    # 4. 归一化因子
    # frac_12: x 中平均有多少点匹配到同一个 gt 点
    # frac_21: gt 中平均有多少点匹配到同一个 x 点
    frac_12 = count1.sum(dim=1) / n_gt  # (B,)
    frac_21 = count2.sum(dim=1) / n_x   # (B,)

    weight1 = weight1 * frac_21.unsqueeze(1)  # (B, N)
    weight2 = weight2 * frac_12.unsqueeze(1)  # (B, M)

    # 5. 加权损失
    loss1 = (1 - exp_dist1 * weight1).mean(dim=1)  # (B,)
    loss2 = (1 - exp_dist2 * weight2).mean(dim=1)  # (B,)

    loss = (loss1 + loss2) / 2  # (B,) 范围 [0, 1]

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss



# =============================================================================
# 1. Karras Schedule Utils
# =============================================================================
def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device='cpu'):
    """
    Karras 噪声调度 (Consistency Models 论文推荐)
    """
    ramp = torch.linspace(0, 1, n, device=device)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas

class ConsistencySchedule(object):
    def __init__(self, sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0, num_steps=18):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho
        self.num_steps = num_steps # 推理时的默认步数

    def __call__(self, num_steps=None):
        # 训练或推理时生成时间步序列
        N = num_steps if num_steps is not None else self.num_steps
        return get_sigmas_karras(N, self.sigma_min, self.sigma_max, self.rho)




# =============================================================================
# 2. Time Embedding
# =============================================================================
class SinusoidalPositionalEmbedding(nn.Module):
    """
    标准的正弦位置编码 (Transformer Style)
    ConTiCoM-3D 作者采用的实现方式
    """
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t):
        """
        t: (B,) time steps
        Returns: (B, dim)
        """
        device = t.device
        half_dim = self.dim // 2
        
        # 计算几何级数衰减的频率: 1 / (10000^(2i/dim))
        exponent = -math.log(self.max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=device) / half_dim
        freqs = torch.exp(exponent)
        
        # (B, 1) * (1, half_dim) -> (B, half_dim)
        args = t[:, None].float() * freqs[None, :]
        
        # 拼接 sin 和 cos: (B, dim)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        # 如果 dim 是奇数，补一个零 (虽然通常 dim 都是偶数)
        if self.dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
        return embedding

# =============================================================================
# 2.1 Inducing Point Attention (Set Transformer ISAB style)
# =============================================================================
class InducingPointAttention(Module):
    """
    Inducing Point Attention - O(NM) complexity point interaction

    Uses M learned inducing points as information bottleneck:
      1. Compress: I' = CrossAttn(Q=I, K=h, V=h)   O(M*N)
      2. Interact: I'' = SelfAttn(I')                O(M^2)
      3. Broadcast: h' = CrossAttn(Q=h, K=I'', V=I'') O(N*M)
      4. Residual: h = h + h'

    Ref: Set Transformer (Lee et al., ICML 2019), Perceiver (Jaegle et al., 2021)
    """
    def __init__(self, dim=256, num_inducing=128, num_heads=4):
        super().__init__()
        assert dim % num_heads == 0, (
            f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        )
        self.inducing_points = nn.Parameter(torch.randn(1, num_inducing, dim) * 0.02)
        self.compress_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.broadcast_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm_h = nn.LayerNorm(dim)

        # Zero-init broadcast output projection so that the module acts as
        # identity at initialization, preserving pretrained checkpoint behavior.
        nn.init.zeros_(self.broadcast_attn.out_proj.weight)
        nn.init.zeros_(self.broadcast_attn.out_proj.bias)

    def forward(self, h):
        """
        h: (B, N, D) point features (already conditioned by prior ResBlock)
        Returns: (B, N, D) features with global context
        """
        ind = self.inducing_points.expand(h.size(0), -1, -1)  # (B, M, D)
        # Step 1: Compress N points -> M inducing points
        ind = self.norm1(ind + self.compress_attn(ind, h, h)[0])  # (B, M, D)
        # Step 2: Inducing points interact with each other
        ind = self.norm2(ind + self.self_attn(ind, ind, ind)[0])  # (B, M, D)
        # Step 3: Broadcast M inducing points -> N points (zero-init at start)
        h = h + self.broadcast_attn(self.norm_h(h), ind, ind)[0]  # (B, N, D)
        return h


# =============================================================================
# 3. Residual Block for ConsistencyPointwiseNet
# =============================================================================
class ConditionedResBlock(Module):
    """
    条件化残差块 (Pre-Activation Style)

    结构: h_in → LayerNorm → Linear1 → Act → Linear2 → + h_in
    每个块有独立的残差连接，确保梯度稳定流动
    """
    def __init__(self, hidden_dim, context_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.linear1 = ConcatSquashLinear(hidden_dim, hidden_dim, context_dim)
        self.linear2 = ConcatSquashLinear(hidden_dim, hidden_dim, context_dim)
        self.act = F.leaky_relu

    def forward(self, h, ctx):
        """
        h: (B, N, hidden_dim)
        ctx: (B, 1, context_dim)
        返回: (B, N, hidden_dim)
        """
        residual = h
        h = self.norm(h)
        h = self.linear1(ctx=ctx, x=h)
        h = self.act(h)
        h = self.linear2(ctx=ctx, x=h)
        return residual + h  # 层间残差连接


# =============================================================================
# 4. Consistency Net - 层间残差架构 + Transformer时间编码 (修复版)
# =============================================================================
class ConsistencyPointwiseNet(Module):
    """
    修复版 ConsistencyPointwiseNet - 使用层间残差连接 + Transformer风格时间编码

    架构:
        时间编码: t → SinusoidalEmbedding(256) → MLP → time_embed_dim
        输入投影: 3 → hidden_dim
        N 个 ResBlock: hidden_dim → hidden_dim (每块有残差)
        输出投影: hidden_dim → 3

    时间编码升级:
        旧: [t, sin(t), cos(t)] (3维, 单一频率)
        新: Transformer风格多频率编码 (256维)
            PE(t, 2i) = sin(t / 10000^(2i/d))
            PE(t, 2i+1) = cos(t / 10000^(2i/d))

    优势:
        - 多频率编码能捕获细粒度时间差异
        - MLP投影增加非线性表达能力
        - 时间信息与context维度平衡 (256 vs 256)
    """
    def __init__(self, point_dim, context_dim, residual=False, time_embed_dim=256,
                 hidden_dim=256, num_blocks=3, use_template=False, num_points=2048,
                 use_inducing_attn=False, num_inducing=128, num_attn_heads=4,
                 inducing_after_block=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.use_template = use_template
        self.use_inducing_attn = use_inducing_attn
        self.inducing_after_block = inducing_after_block
        # residual 参数保留用于兼容性，但不再使用

        if use_inducing_attn:
            assert inducing_after_block < num_blocks, (
                f"inducing_after_block ({inducing_after_block}) must be "
                f"< num_blocks ({num_blocks})"
            )

        # ========== Template 几何先验 (可选) ==========
        if use_template:
            self.template = nn.Parameter(torch.randn(1, num_points, 3) * 0.1)
            self.template_proj = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        # ========== 时间编码模块 (Transformer风格) ==========
        # 1. 正弦位置编码: t → (B, time_embed_dim)
        self.time_encoder = SinusoidalPositionalEmbedding(time_embed_dim)

        # 2. 时间嵌入 MLP: time_embed_dim → time_embed_dim
        #    增加非线性表达能力，参考 Diffusion Models 标准实现
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),  # Swish 激活，Diffusion 模型常用
            nn.Linear(time_embed_dim * 4, time_embed_dim),
        )

        # ========== 主网络 ==========
        # context_dim + time_embed_dim (现在是 256 + 256 = 512)
        ctx_dim = context_dim + time_embed_dim

        # 输入投影: 3 → hidden_dim
        self.input_proj = ConcatSquashLinear(point_dim, hidden_dim, ctx_dim)

        # N 个残差块: hidden_dim → hidden_dim
        self.res_blocks = ModuleList([
            ConditionedResBlock(hidden_dim, ctx_dim)
            for _ in range(num_blocks)
        ])

        # Inducing Point Attention (optional)
        if use_inducing_attn:
            self.inducing_attn = InducingPointAttention(
                dim=hidden_dim, num_inducing=num_inducing, num_heads=num_attn_heads
            )

        # 输出层: LayerNorm + 投影 hidden_dim → 3
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = ConcatSquashLinear(hidden_dim, point_dim, ctx_dim)

    def forward(self, x, t, context):
        """
        x: (B, N, 3) 噪声点
        t: (B,) 时间 (TrigFlow 的 t，范围 [0, π/2])
        context: (B, F) VAE latent
        返回: (B, N, 3) 速度场
        """
        batch_size = x.size(0)

        # ========== 时间编码 (Transformer风格) ==========
        # 1. 正弦编码: (B,) → (B, time_embed_dim)
        #    注意: TrigFlow 的 t 范围是 [0, π/2]，需要缩放以利用完整频率范围
        #    标准做法: 乘以一个缩放因子使其覆盖更大范围
        t_scaled = t * 1000.0 / (np.pi / 2)  # 归一化到 [0, 1000]
        time_emb = self.time_encoder(t_scaled)  # (B, time_embed_dim)

        # 2. MLP 投影: (B, time_embed_dim) → (B, time_embed_dim)
        time_emb = self.time_mlp(time_emb)  # (B, time_embed_dim)

        # 3. 扩展维度以匹配点云: (B, time_embed_dim) → (B, 1, time_embed_dim)
        time_emb = time_emb.view(batch_size, 1, -1)

        # ========== Context 处理 ==========
        context = context.view(batch_size, 1, -1)  # (B, 1, F)

        # 拼接时间嵌入和 context
        ctx_emb = torch.cat([time_emb, context], dim=-1)  # (B, 1, time_embed_dim + F)

        # ========== 主网络前向传播 ==========
        # 输入投影
        h = self.input_proj(ctx=ctx_emb, x=x)
        h = F.leaky_relu(h)

        # Template 几何先验注入
        if self.use_template:
            h_tpl = self.template_proj(self.template.expand(batch_size, -1, -1))
            h = h + h_tpl

        # 残差块 (每块有层间残差) + optional inducing attention
        for i, block in enumerate(self.res_blocks):
            h = block(h, ctx_emb)
            if self.use_inducing_attn and i == self.inducing_after_block:
                h = self.inducing_attn(h)

        # 输出投影
        h = self.output_norm(h)
        out = self.output_proj(ctx=ctx_emb, x=h)

        # 直接输出，不使用外层残差
        # 网络直接预测速度场 v_θ，而非增量
        return out


# =============================================================================
# 4.1 AdaLN (Adaptive Layer Normalization) - 深度条件注入
# =============================================================================
class AdaLN(Module):
    """
    Adaptive Layer Normalization - 用条件向量调制 LayerNorm 的 scale 和 shift

    这是条件扩散模型的标准做法 (DiT, ADM 等)
    比简单拼接 context 更有效地注入条件信息
    """
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        # 从条件向量生成 scale (gamma) 和 shift (beta)
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 2)
        )

        # 初始化: scale=1, shift=0 (identity transform)
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, cond):
        """
        x: (B, N, hidden_dim) 特征
        cond: (B, cond_dim) 条件向量
        """
        # LayerNorm
        h = self.norm(x)

        # 生成 scale 和 shift
        params = self.proj(cond)  # (B, hidden_dim*2)
        gamma, beta = params.chunk(2, dim=-1)  # 各 (B, hidden_dim)

        # 扩展维度以广播: (B, hidden_dim) -> (B, 1, hidden_dim)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        # 调制: h * (1 + gamma) + beta
        return h * (1 + gamma) + beta


class EnhancedConditionedResBlock(Module):
    """
    增强版条件化残差块 - 使用 AdaLN 进行深度条件注入

    结构: h_in → AdaLN → Linear1 → Act → AdaLN → Linear2 → + h_in

    相比原版:
    - 使用 AdaLN 替代 LayerNorm + ConcatSquash
    - 条件信息通过调制 (scale/shift) 注入，而非简单拼接
    - 每个 block 两次 AdaLN，强化条件影响
    """
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.adaln1 = AdaLN(hidden_dim, cond_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.adaln2 = AdaLN(hidden_dim, cond_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

        # 零初始化最后一层，使残差块初始为恒等映射
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, h, cond):
        """
        h: (B, N, hidden_dim)
        cond: (B, cond_dim) 条件向量 (不是 B,1,cond_dim)
        返回: (B, N, hidden_dim)
        """
        residual = h
        h = self.adaln1(h, cond)
        h = self.linear1(h)
        h = F.silu(h)  # SiLU 比 LeakyReLU 更平滑
        h = self.adaln2(h, cond)
        h = self.linear2(h)
        return residual + h


class ConsistencyPointwiseNetV2(Module):
    """
    增强版 ConsistencyPointwiseNet - 更大容量 + AdaLN 深度条件注入

    改进点:
    1. hidden_dim: 256 → 512 (2x 容量)
    2. num_blocks: 3 → 6 (2x 深度)
    3. 条件注入: ConcatSquash → AdaLN (更有效的条件调制)
    4. 激活函数: LeakyReLU → SiLU (更平滑)

    参数量: ~11M (原版 ~2.76M)
    """
    def __init__(self, point_dim=3, context_dim=256, residual=False, time_embed_dim=256,
                 hidden_dim=512, num_blocks=6, use_template=False, num_points=2048):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.num_blocks = num_blocks
        self.use_template = use_template

        # ========== Template 几何先验 (可选) ==========
        if use_template:
            self.template = nn.Parameter(torch.randn(1, num_points, 3) * 0.1)
            self.template_proj = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        # ========== 时间编码模块 ==========
        self.time_encoder = SinusoidalPositionalEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim),
        )

        # ========== 条件融合 ==========
        # context + time → cond_dim
        cond_dim = context_dim + time_embed_dim  # 256 + 256 = 512

        # ========== 主网络 ==========
        # 输入投影: 3 → hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # N 个增强残差块
        self.res_blocks = ModuleList([
            EnhancedConditionedResBlock(hidden_dim, cond_dim)
            for _ in range(num_blocks)
        ])

        # 输出层
        self.output_adaln = AdaLN(hidden_dim, cond_dim)
        self.output_proj = nn.Linear(hidden_dim, point_dim)

        # 零初始化输出层
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, t, context):
        """
        x: (B, N, 3) 噪声点
        t: (B,) 时间
        context: (B, F) VAE latent
        返回: (B, N, 3) 速度场
        """
        batch_size = x.size(0)

        # ========== 时间编码 ==========
        t_scaled = t * 1000.0 / (np.pi / 2)
        time_emb = self.time_encoder(t_scaled)  # (B, time_embed_dim)
        time_emb = self.time_mlp(time_emb)  # (B, time_embed_dim)

        # ========== 条件融合 ==========
        # 拼接 time 和 context: (B, time_embed_dim + context_dim)
        cond = torch.cat([time_emb, context], dim=-1)  # (B, cond_dim)

        # ========== 主网络 ==========
        h = self.input_proj(x)  # (B, N, hidden_dim)

        # Template 几何先验注入
        if self.use_template:
            h_tpl = self.template_proj(self.template.expand(batch_size, -1, -1))
            h = h + h_tpl

        for block in self.res_blocks:
            h = block(h, cond)

        h = self.output_adaln(h, cond)
        out = self.output_proj(h)  # (B, N, 3)

        return out


# =============================================================================
# Step 5: 一致性模型主类 (ConsistencyPoint) - 重写核心部分
# =============================================================================

class ConsistencyPoint(Module):
    def __init__(self, net, schedule, sigma_data, lambda_scale=10.0):
        super().__init__()
        self.net = net
        self.schedule = schedule
        self.sigma_data = sigma_data # 论文建议设为 1.0
        self.lambda_scale = lambda_scale  # Scale 约束权重，防止输出坍缩
        # 论文中 T_max = pi/2
        self.T_max = np.pi / 2

    def get_loss_conticom(self, x_0, context, lambda_fm=1.0, lambda_cd=0.0,
                           lambda_rep=0.0, rep_k=4, rep_delta=0.12,
                           reduction='mean',
                           t_sampling='uniform', t_min=0.0, fixed_noise=None, fixed_t=None,
                           fm_t_adaptive=False):
        """
        ConTiCoM-3D 训练逻辑 (Algorithm 1) + Repulsion Loss

        Args:
            x_0: (B, N, 3) 真实点云
            context: (B, F) VAE 的潜在变量 z
            lambda_fm: Flow Matching Loss 权重 (默认 1.0)
            lambda_cd: Chamfer Loss 权重
            lambda_rep: Repulsion Loss 权重 (默认 0.0，建议 0.5)
            rep_k: Repulsion Loss 的 K 近邻数量 (默认 4)
            rep_delta: Repulsion Loss 的排斥阈值 (默认 0.12，适用于 shape_unit)
            t_sampling: 时间采样策略
                - 'uniform': 均匀采样 t ~ U(t_min, T_max)
                - 'log_uniform': 对数均匀采样，偏向大t值
                - 'cosine': 余弦采样，偏向两端
                - 'high_t': 主要采样大t值 t ~ T_max - U(0,1)^2 * (T_max - t_min)
            t_min: 最小时间值 (默认0.0，建议设为0.3*T_max以避免过于简单的样本)
            fixed_noise: 固定噪声 (B, N, 3)，用于过拟合测试
            fixed_t: 固定时间值 (标量)，用于过拟合测试
        """
        batch_size = x_0.size(0)
        device = x_0.device

        # 1. 时间 t
        if fixed_t is not None:
            # 使用固定时间
            t = torch.full((batch_size,), fixed_t, device=device)
        elif t_sampling == 'uniform':
            # 均匀采样 t ~ U(t_min, T_max)
            t = torch.rand(batch_size, device=device) * (self.T_max - t_min) + t_min
        elif t_sampling == 'log_uniform':
            # 对数均匀采样 - 偏向大t值
            u = torch.rand(batch_size, device=device)
            t = t_min + (self.T_max - t_min) * (1 - torch.log1p(-u * (1 - torch.exp(t_min - self.T_max))) / (t_min - self.T_max))
            t = t.clamp(t_min, self.T_max)
        elif t_sampling == 'high_t':
            # 偏向大t值: t = T_max - U^2 * (T_max - t_min)
            u = torch.rand(batch_size, device=device)
            t = self.T_max - (u ** 2) * (self.T_max - t_min)
        elif t_sampling == 'fixed_max':
            # 固定 t = T_max (pi/2)，强制网络完全依赖 context
            t = torch.full((batch_size,), self.T_max, device=device)
        elif t_sampling == 'near_max':
            # 在 [T_max - 0.02, T_max] 范围内均匀采样，cos(t) < 0.02
            t = self.T_max - torch.rand(batch_size, device=device) * 0.02
        else:
            # 默认均匀采样
            t = torch.rand(batch_size, device=device) * (self.T_max - t_min) + t_min

        # 2. 噪声 z
        if fixed_noise is not None:
            # 使用固定噪声
            z = fixed_noise
        else:
            # 随机采样噪声
            z = torch.randn_like(x_0) * self.sigma_data

        # 3. 构造 TrigFlow 噪声样本 x_t
        # x_t = cos(t)x_0 + sin(t)z
        cos_t = torch.cos(t).view(-1, 1, 1)
        sin_t = torch.sin(t).view(-1, 1, 1)
        x_t = cos_t * x_0 + sin_t * z

        # 4. 网络预测速度 v_theta
        # 输入归一化: x_t / sigma_d (如果 sigma_d=1 则不变)
        # [Fix] 移除 t * 100.0 缩放，因为 GaussianFourierProjection 已经包含了 scale=30.0
        v_theta = self.net(x_t / self.sigma_data, t, context)

        # 5. 计算 FM Loss (物理速度场回归)
        # 真实速度 target = cos(t)z - sin(t)x_0
        v_target = cos_t * z - sin_t * x_0
        
        # FM Loss: || sigma_d * v_theta - v_target ||^2
        # 注意论文公式里有 sigma_d 乘子
        # (B, N, 3)
        loss_fm_raw = F.mse_loss(self.sigma_data * v_theta, v_target, reduction='none')
        # (B, ) - Mean over points and coords
        loss_fm_sample = loss_fm_raw.mean(dim=(1, 2))

        # 6. 计算一致性预测 f_theta (单步生成结果)
        # f_theta = cos(t)x_t - sin(t) * sigma_d * v_theta
        x_0_pred = cos_t * x_t - sin_t * self.sigma_data * v_theta

        # 7. 计算 Chamfer Loss (几何约束) - 保留用于回退
        # 注意: 默认 lambda_cd=0，不使用标准 CD
        loss_cd_sample = chamfer_distance_loss(x_0_pred, x_0, reduction='none')

        # 7.1 计算 Repulsion Loss (点密度均匀性约束)
        # 惩罚点之间距离过近，促进均匀分布，改善 EMD 指标
        loss_rep_sample = torch.zeros(batch_size, device=device)
        if lambda_rep > 0:
            loss_rep_sample = repulsion_loss(
                x_0_pred, k=rep_k, delta=rep_delta, reduction='none'
            )

        # 8. Scale 约束 - 防止 CD Loss 导致输出坍缩
        # 按样本计算预测点云的 std，强制接近目标 std
        # x_0_pred: (B, N, 3), x_0: (B, N, 3)
        x_0_pred_std = x_0_pred.std(dim=(1, 2))  # (B,) 每个样本的 std
        x_0_target_std = x_0.std(dim=(1, 2))     # (B,) 每个样本的 std
        # 使用相对误差: |pred_std - target_std| / target_std
        loss_scale = torch.abs(x_0_pred_std - x_0_target_std) / (x_0_target_std + 1e-6)  # (B,)

        # 9. t-adaptive FM weighting: scale FM loss by cos(t) per sample
        # At low t: cos(t)≈1, FM fully active (correspondence is clear)
        # At high t: cos(t)≈0, FM fades out (correspondence is lost)
        if fm_t_adaptive and lambda_fm > 0:
            fm_weight = torch.cos(t)  # (B,)
            loss_fm_sample = loss_fm_sample * fm_weight

        # 10. 总损失 (Per sample)
        loss_total_sample = (lambda_fm * loss_fm_sample +
                             lambda_cd * loss_cd_sample +
                             lambda_rep * loss_rep_sample +
                             self.lambda_scale * loss_scale)

        if reduction == 'mean':
            return loss_total_sample.mean(), loss_fm_sample.mean(), loss_cd_sample.mean(), loss_rep_sample.mean(), x_0_pred
        else:
            # 返回: 标量均值用于反向传播, 以及每个样本的loss用于日志, 以及预测的 x_0
            return loss_total_sample.mean(), loss_fm_sample.mean(), loss_cd_sample.mean(), loss_rep_sample.mean(), loss_total_sample, x_0_pred

    def sample(self, num_points, context, num_steps=1, stochastic=False, point_dim=3):
        """
        ConTiCoM 采样 (支持单步或多步 DDIM-style)

        单步 (num_steps=1): 直接从纯噪声生成 x_0
        多步 (num_steps>1): 使用 TrigFlow 精确公式逐步去噪
        """
        batch_size = context.size(0)
        device = context.device
        
        # 初始噪声: x_T ~ N(0, sigma_d^2 I)
        x = torch.randn(batch_size, num_points, point_dim, device=device) * self.sigma_data
        
        # 单步生成 (S=1) [cite: 173]
        if num_steps == 1:
            t = torch.full((batch_size,), self.T_max, device=device)
            # T=pi/2 时, cos=0, sin=1 => x_0 = -sigma_d * v_theta
            # [Fix] 移除 t * 100.0
            v_theta = self.net(x / self.sigma_data, t, context)
            x_0 = -self.sigma_data * v_theta
            return x_0
            
        # 多步采样 (S>1) - 使用 TrigFlow 精确公式 (非 Euler 近似)
        #
        # TrigFlow ODE 的精确解:
        #   x_t = cos(t) * x_0 + sin(t) * z
        #   v = cos(t) * z - sin(t) * x_0  (训练目标)
        #
        # 从 x_t 恢复 x_0:
        #   x_0_pred = cos(t) * x_t - sin(t) * σ_d * v_θ
        #
        # 精确更新到 t' = t - Δ (DDIM-style):
        #   简化后得到 (三角恒等式):
        #   x_{t-Δ} = cos(Δ) * x_t - sin(Δ) * σ_d * v_θ
        #
        times = torch.linspace(self.T_max, 0, num_steps + 1, device=device)

        for i in range(num_steps):
            t_cur = times[i]
            t_next = times[i+1]
            delta = t_cur - t_next  # 正的时间步长 (因为 t_cur > t_next)

            # 当前时间 t 的 batch
            t_input = torch.full((batch_size,), t_cur, device=device)

            # 预测速度
            v_theta = self.net(x / self.sigma_data, t_input, context)

            # TrigFlow 精确更新公式 (DDIM-style):
            # x_{t-Δ} = cos(Δ) * x_t - sin(Δ) * σ_d * v_θ
            cos_delta = torch.cos(delta)
            sin_delta = torch.sin(delta)
            x = cos_delta * x - sin_delta * self.sigma_data * v_theta

        return x
