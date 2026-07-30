"""
FlowVAE + ConTiCoM-3D 模型定义

架构:
- Encoder: PointNetEncoder (复用)
- Prior Flow: build_latent_flow (复用)
- Decoder: ConsistencyPoint (实现 ConTiCoM-3D 的 FM+CD 训练)
"""

import os

import torch
from torch.nn import Module

from .common import reparameterize_gaussian, gaussian_entropy, standard_normal_logprob, truncated_normal_
from .encoders import PointNetEncoder
from .consistency import ConsistencySchedule, ConsistencyPointwiseNet, ConsistencyPointwiseNetV2, ConsistencyPoint
from .flow import build_latent_flow


class ConsistencyFlowVAE(Module):
    """
    FlowVAE + ConTiCoM-3D
    """

    def __init__(self, args):
        """
        Args:
            args: 参数对象
        """
        super().__init__()
        self.args = args

        # 参数提取
        latent_dim = getattr(args, 'latent_dim', 256)
        # ConTiCoM 的数据标准差通常设为 1.0
        sigma_data = getattr(args, 'sigma_data', 1.0)
        # Scale 约束权重，防止 CD Loss 导致输出坍缩
        lambda_scale = getattr(args, 'lambda_scale', 10.0)

        # 下面这些参数主要用于 Schedule 和 Network 构建，保留即可
        sigma_min = getattr(args, 'sigma_min', 0.002)
        sigma_max = getattr(args, 'sigma_max', 80.0)
        rho = getattr(args, 'rho', 7.0)
        num_steps = getattr(args, 'num_steps', 18)
        residual = getattr(args, 'residual', True)
        time_embed_dim = getattr(args, 'time_embed_dim', 256)

        # V2 网络参数 (增强版)
        use_v2_net = getattr(args, 'use_v2_net', False)
        hidden_dim = getattr(args, 'consistency_hidden_dim', None) or (512 if use_v2_net else 256)
        num_blocks = getattr(args, 'consistency_num_blocks', None) or (6 if use_v2_net else 3)

        # Template 几何先验参数
        use_template = getattr(args, 'use_template', False)
        num_points = getattr(args, 'sample_num_points', 2048)

        # Inducing Point Attention 参数
        use_inducing_attn = getattr(args, 'use_inducing_attn', False)
        num_inducing = getattr(args, 'num_inducing', 128)
        num_attn_heads = getattr(args, 'num_attn_heads', 4)
        inducing_after_block = getattr(args, 'inducing_after_block', 0)

        # 1. Encoder
        self.encoder = PointNetEncoder(latent_dim)

        # 2. Prior Flow
        self.flow = build_latent_flow(args)

        # 3. Consistency Model (ConTiCoM Decoder)
        # Schedule 主要用于推理时的多步时间离散化
        schedule = ConsistencySchedule(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            rho=rho,
            num_steps=num_steps
        )

        # 选择网络版本 / backbone (env var overrides args, for trainer-agnostic HPC use)
        consistency_backbone = os.environ.get('FSCP_CONSISTENCY_BACKBONE') or getattr(args, 'consistency_backbone', 'mlp')
        if consistency_backbone == 'pvcnn':
            # PVCNN heavy backbone (architecture-ablation baseline): voxelization + 3D conv.
            # Drop-in: forward(x, t, context) -> (B, N, 3), same signature as the MLP net.
            from .pvcnn import PVCNNDecoder
            pvcnn_hidden = getattr(args, 'consistency_hidden_dim', None) or 512
            net = PVCNNDecoder(context_dim=latent_dim, hidden_dim=pvcnn_hidden, out_dim=3)
        elif use_v2_net:
            # V2: 增强版网络 (更大容量 + AdaLN)
            # Note: Inducing attention is only supported on V1 net.
            # V2 uses AdaLN which has a different conditioning mechanism.
            net = ConsistencyPointwiseNetV2(
                point_dim=3,
                context_dim=latent_dim,
                time_embed_dim=time_embed_dim,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
                use_template=use_template,
                num_points=num_points,
            )
        else:
            # V1: 原版网络
            net = ConsistencyPointwiseNet(
                point_dim=3,
                context_dim=latent_dim,
                time_embed_dim=time_embed_dim,
                residual=residual,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
                use_template=use_template,
                num_points=num_points,
                use_inducing_attn=use_inducing_attn,
                num_inducing=num_inducing,
                num_attn_heads=num_attn_heads,
                inducing_after_block=inducing_after_block,
            )

        self.consistency = ConsistencyPoint(
            net=net,
            schedule=schedule,
            sigma_data=sigma_data,
            lambda_scale=lambda_scale
        )

    def get_loss(self, x, kl_weight=0, lambda_fm=1.0, lambda_cd=None, writer=None, it=None, t_sampling='uniform', t_min=0.0,
                 fixed_noise=None, fixed_t=None, freeze_vae=True):
        """
        计算训练损失 (ConTiCoM-3D: FM + CD + VAE)

        Args:
            x: (B, N, 3) 输入点云 (应归一化到 [-1, 1] 或单位球)
            kl_weight: VAE KL 散度权重 (当 freeze_vae=False 时生效)
            lambda_fm: Flow Matching Loss 权重 (默认 1.0)
            lambda_cd: Chamfer Distance Loss 权重 (默认使用 args.lambda_cd)
            writer: TensorBoard writer
            it: 当前迭代次数
            t_sampling: 时间采样策略 ('uniform', 'log_uniform', 'high_t')
            t_min: 最小时间值 (避免过于简单的样本)
            fixed_noise: 固定噪声 (B, N, 3)，用于过拟合测试
            fixed_t: 固定时间值 (标量)，用于过拟合测试
            freeze_vae: 是否冻结 VAE (Encoder + Flow)
                - True: 不计算 VAE loss，encoder 使用 no_grad
                - False: 计算完整 VAE loss (entropy + prior)

        Returns:
            loss: 总损失
            loss_dict: 各分量损失字典
        """
        batch_size, _, _ = x.size()

        # --- Encoder 部分 ---
        if freeze_vae:
            # 冻结模式: 不计算 VAE 梯度
            with torch.no_grad():
                z_mu, z_sigma = self.encoder(x)
            z = z_mu  # 确定性编码
            loss_entropy = 0.0
            loss_prior = 0.0
            loss_vae = 0.0
        else:
            # 训练模式: 计算完整 VAE loss
            z_mu, z_sigma = self.encoder(x)

            # 重参数化采样 z ~ q(z|x)
            z = reparameterize_gaussian(mean=z_mu, logvar=z_sigma)  # (B, F)

            # === VAE Loss 计算 ===
            # 1. 后验熵 H[Q(z|X)]
            entropy = gaussian_entropy(logvar=z_sigma)  # (B,)

            # 2. 先验概率 P(z) - 通过 Flow 计算
            # Flow 前向: z -> w (标准高斯空间)
            w, delta_log_pw = self.flow(z, torch.zeros([batch_size, 1], device=x.device), reverse=False)

            # w 在标准高斯下的对数概率
            log_pw = standard_normal_logprob(w).view(batch_size, -1).sum(dim=1, keepdim=True)  # (B, 1)

            # z 的先验对数概率: log P(z) = log P(w) - log |det(dw/dz)|
            log_pz = log_pw - delta_log_pw.view(batch_size, 1)  # (B, 1)

            # 3. VAE Loss 分量
            # KL[Q(z|X) || P(z)] = -H[Q(z|X)] - E_q[log P(z)]
            loss_entropy = -entropy.mean()  # 负熵
            loss_prior = -log_pz.mean()     # 负先验
            loss_vae = loss_entropy + loss_prior

        # --- ConTiCoM 部分 ---
        # 调用 ConsistencyPoint 的 get_loss_conticom
        # 实现 Flow Matching + Chamfer Loss
        cur_lambda_cd = lambda_cd if lambda_cd is not None else getattr(self.args, 'lambda_cd', 1.0)
        loss_total, loss_fm, loss_cd, loss_samples, x_0_pred = self.consistency.get_loss_conticom(
            x_0=x,
            context=z,
            lambda_fm=lambda_fm,
            lambda_cd=cur_lambda_cd,
            reduction='none',
            t_sampling=t_sampling,
            t_min=t_min,
            fixed_noise=fixed_noise,
            fixed_t=fixed_t
        )

        # --- 总损失 ---
        # loss = FM + λ_cd*CD + kl_weight*VAE
        if freeze_vae:
            loss = loss_total
        else:
            loss = loss_total + kl_weight * loss_vae

        # 记录日志
        if writer is not None:
            writer.add_scalar('train/loss_total', loss.item() if torch.is_tensor(loss) else loss, it)
            writer.add_scalar('train/loss_fm', loss_fm.item() if torch.is_tensor(loss_fm) else loss_fm, it)
            writer.add_scalar('train/loss_cd', loss_cd.item() if torch.is_tensor(loss_cd) else loss_cd, it)
            writer.add_scalar('train/z_mean', z_mu.mean().item(), it)
            writer.add_scalar('train/z_var', (0.5 * z_sigma).exp().mean().item(), it)
            if not freeze_vae:
                writer.add_scalar('train/loss_vae', loss_vae.item() if torch.is_tensor(loss_vae) else loss_vae, it)
                writer.add_scalar('train/loss_entropy', loss_entropy.item() if torch.is_tensor(loss_entropy) else loss_entropy, it)
                writer.add_scalar('train/loss_prior', loss_prior.item() if torch.is_tensor(loss_prior) else loss_prior, it)

        # Return breakdown for logging
        loss_dict = {
            'fm': loss_fm.item() if torch.is_tensor(loss_fm) else loss_fm,
            'cd': loss_cd.item() if torch.is_tensor(loss_cd) else loss_cd,
            'vae': loss_vae.item() if torch.is_tensor(loss_vae) else loss_vae,
            'entropy': loss_entropy.item() if torch.is_tensor(loss_entropy) else loss_entropy,
            'prior': loss_prior.item() if torch.is_tensor(loss_prior) else loss_prior,
            'total_gen': loss_total.item() if torch.is_tensor(loss_total) else loss_total
        }
        return loss, loss_dict

    def sample(self, w, num_points, num_steps=1, stochastic=False, truncate_std=None):
        """
        从潜在空间采样生成点云
        """
        batch_size, _ = w.size()

        # 截断采样 (可选)
        if truncate_std is not None:
            w = truncated_normal_(w, mean=0, std=1, trunc_std=truncate_std)

        # Flow Reverse: w -> z
        z = self.flow(w, reverse=True).view(batch_size, -1)

        # Consistency Sampling (调用修改后的 sample 方法)
        samples = self.consistency.sample(
            num_points=num_points,
            context=z,
            num_steps=num_steps,
            stochastic=stochastic
        )

        return samples

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z, num_points, num_steps=1, stochastic=False):
        return self.consistency.sample(
            num_points=num_points,
            context=z,
            num_steps=num_steps,
            stochastic=stochastic
        )

    def reconstruct(self, x, num_steps=1, stochastic=False):
        num_points = x.size(1)
        z_mu, z_sigma = self.encoder(x)
        z = reparameterize_gaussian(mean=z_mu, logvar=z_sigma)
        return self.decode(z, num_points, num_steps, stochastic)
