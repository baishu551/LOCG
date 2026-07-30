"""
点云生成模型标准评估脚本

评估指标 (标准三指标):
| 指标 | 说明 | 理想值 |
|------|------|--------|
| 1-NNA | 1-Nearest Neighbor Accuracy | 接近 50% |
| MMD-CD | Minimum Matching Distance (CD) | 越低越好 |
| COV-CD | Coverage (CD) | 越高越好 |

使用方法:
  python experiments/evaluate.py --ckpt path/to/checkpoint.pt
"""

import os
import sys
import argparse
import time
import torch
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.dataset import ShapeNetCore
from models.vae_flow_consistency import ConsistencyFlowVAE
from evaluation.evaluation_metrics import _pairwise_EMD_CD_, lgan_mmd_cov, knn


def seed_all(seed):
    """设置所有随机种子，保证结果可重复"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def sync_if_cuda(device):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def parse_categories(value):
    """Parse a comma-separated category list."""
    if value is None:
        return None
    if isinstance(value, str):
        return [item.strip() for item in value.split(',') if item.strip()]
    return list(value)


def resolve_categories(args, model_args):
    """Resolve evaluation categories while preserving the old single-category CLI."""
    categories = parse_categories(args.categories)
    if categories:
        if len(categories) == 1 and categories[0].lower() in ('checkpoint', 'ckpt', 'model'):
            ckpt_categories = getattr(model_args, 'categories', None)
            categories = parse_categories(ckpt_categories)
            if not categories:
                raise ValueError('Checkpoint args do not contain categories; pass --category or --categories explicitly.')
            return categories, 'checkpoint args.categories'
        return categories, '--categories'

    return [args.category], '--category'


def farthest_point_sample(xyz, npoint):
    """
    FPS (Farthest Point Sampling) - 最远点采样

    用于从过采样的点云中选择均匀分布的点，可改善 EMD 指标

    Args:
        xyz: (B, N, 3) 点云
        npoint: 采样后的点数
    Returns:
        (B, npoint, 3) 采样后的点云
    """
    device = xyz.device
    B, N, C = xyz.shape

    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    result = xyz[batch_indices.unsqueeze(-1), centroids, :]
    return result


def normalize_point_clouds(pcs, scale_mode, global_std=None, global_min=None, global_max=None):
    """
    对点云进行归一化，与数据集的归一化方式保持一致

    Args:
        pcs: (B, N, 3) 点云 tensor
        scale_mode: 归一化方式
        global_std: 全局标准差 (仅 global_unit 模式需要)
        global_min: 全局最小值 (仅 global_bbox 模式需要)
        global_max: 全局最大值 (仅 global_bbox 模式需要)
    """
    if scale_mode == 'global_bbox':
        # 全局归一化：所有样本共用同一 shift/scale
        shift = ((global_min + global_max) / 2).reshape(1, 1, 3).to(pcs.device)
        scale = ((global_max - global_min).max() / 2).reshape(1, 1, 1).to(pcs.device)
        pcs = (pcs - shift) / scale
        return pcs

    for i in range(pcs.size(0)):
        pc = pcs[i]
        if scale_mode == 'shape_sphere':
            shift = pc.mean(dim=0, keepdim=True)
            dist = torch.norm(pc - shift, dim=1, p=2)
            scale = dist.max().reshape(1, 1)
        elif scale_mode == 'shape_bbox':
            pc_max, _ = pc.max(dim=0, keepdim=True)
            pc_min, _ = pc.min(dim=0, keepdim=True)
            shift = ((pc_min + pc_max) / 2).view(1, 3)
            scale = (pc_max - pc_min).max().reshape(1, 1) / 2
        elif scale_mode == 'shape_unit':
            shift = pc.mean(dim=0).reshape(1, 3)
            scale = pc.flatten().std().reshape(1, 1)
        elif scale_mode == 'global_unit':
            shift = pc.mean(dim=0).reshape(1, 3)
            scale = global_std.reshape(1, 1).to(pc.device)
        else:
            shift = torch.zeros([1, 3], device=pc.device)
            scale = torch.ones([1, 1], device=pc.device)
        pcs[i] = (pc - shift) / scale
    return pcs


def normalize_global_unit_sphere(ref_pcs, gen_pcs):
    """
    Table 1 全局归一化到单位球: 所有样本共用一个 scale

    步骤:
      1. 每个样本独立中心化 (减去各自质心)
      2. 从 ref 数据计算全局最大半径 (所有样本中点到质心的最大 L2 距离)
      3. 用同一个 scale 归一化 ref 和 gen，使所有 ref 点落在单位球内

    Args:
        ref_pcs: (B1, N, 3) 参考点云
        gen_pcs: (B2, N, 3) 生成点云
    Returns:
        ref_normed, gen_normed
    """
    # 1. 中心化: 每个样本减去自身质心
    ref_centered = ref_pcs - ref_pcs.mean(dim=1, keepdim=True)
    gen_centered = gen_pcs - gen_pcs.mean(dim=1, keepdim=True)

    # 2. 从 ref 计算全局最大半径 (L2 距离)
    ref_radii = ref_centered.norm(dim=2)  # (B1, N)
    global_scale = ref_radii.max()        # 全局最大半径

    # 3. 用同一个 scale 归一化
    ref_normed = ref_centered / global_scale
    gen_normed = gen_centered / global_scale

    print(f"  [Global Unit Sphere] global_scale (max radius from ref)={global_scale.item():.4f}")
    print(f"  [Global Unit Sphere] ref max radius after norm: {ref_normed.norm(dim=2).max().item():.4f}")
    print(f"  [Global Unit Sphere] gen max radius after norm: {gen_normed.norm(dim=2).max().item():.4f}")

    return ref_normed, gen_normed


def normalize_unit_sphere(pcs, eps=1e-12):
    """
    将点云归一化到单位球（与训练代码 train-scm-ddp.py 中的实现一致）

    每个样本独立归一化：
      1) 平移到中心（减去 centroid）
      2) 按最大半径缩放到 1（max ||p|| = 1）

    Args:
        pcs: (B, N, 3) 点云 tensor
        eps: 防止除零的小常数
    """
    center = pcs.mean(dim=1, keepdim=True)                 # (B,1,3)
    pcs0 = pcs - center
    radius = pcs0.norm(dim=2).amax(dim=1, keepdim=True)    # (B,1)
    radius = radius.view(-1, 1, 1)                         # (B,1,1)
    return pcs0 / (radius + eps)


def load_model(ckpt_path, device, use_v2_net=False, consistency_hidden_dim=256, consistency_num_blocks=3, auto_detect=True):
    """
    加载模型

    默认使用 V1 网络参数：
    - use_v2_net = False
    - consistency_hidden_dim = 256
    - consistency_num_blocks = 3

    Args:
        auto_detect: 如果为 True，当加载失败时自动尝试使用 checkpoint 中保存的参数
    """
    from argparse import Namespace

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt['state_dict']

    def infer_hidden_dim_from_state_dict(sd, model_args):
        if getattr(model_args, 'consistency_backbone', 'mlp') != 'pvcnn':
            return None
        for key in ('consistency.net.time_embed.1.weight', 'consistency.net.context_proj.0.weight'):
            if key in sd:
                return int(sd[key].shape[0])
        return None

    # 从 checkpoint 获取参数或使用默认值
    if 'args' in ckpt:
        args = ckpt['args']
        # 保存 checkpoint 中的网络参数
        ckpt_use_v2_net = getattr(args, 'use_v2_net', False)
        ckpt_hidden_dim = getattr(args, 'consistency_hidden_dim', 256)
        ckpt_num_blocks = getattr(args, 'consistency_num_blocks', 3)
        ckpt_use_inducing_attn = getattr(args, 'use_inducing_attn', False)
        ckpt_num_inducing = getattr(args, 'num_inducing', 128)
        ckpt_num_attn_heads = getattr(args, 'num_attn_heads', 4)
        ckpt_inducing_after_block = getattr(args, 'inducing_after_block', 0)
        inferred_hidden_dim = infer_hidden_dim_from_state_dict(state_dict, args)
        if inferred_hidden_dim is not None and ckpt_hidden_dim == 256:
            ckpt_hidden_dim = inferred_hidden_dim
    else:
        args = Namespace(
            latent_dim=256,
            latent_flow_depth=14,
            latent_flow_hidden_dim=256,
            residual=True,
            sigma_data=0.28,
            time_embed_dim=256,
        )
        ckpt_use_v2_net = False
        ckpt_hidden_dim = 256
        ckpt_num_blocks = 3
        ckpt_use_inducing_attn = False
        ckpt_num_inducing = 128
        ckpt_num_attn_heads = 4
        ckpt_inducing_after_block = 0
        inferred_hidden_dim = infer_hidden_dim_from_state_dict(state_dict, args)
        if inferred_hidden_dim is not None:
            ckpt_hidden_dim = inferred_hidden_dim

    # 首先尝试使用命令行指定的网络参数（默认 V1）
    # Default to the architecture saved in the checkpoint. This keeps diagnostic
    # item-4 variants such as V2/AdaLN and inducing-attention evaluable. Passing
    # --no_auto_detect restores the old behavior and forces CLI architecture args.
    if auto_detect:
        args.use_v2_net = ckpt_use_v2_net
        args.consistency_hidden_dim = ckpt_hidden_dim
        args.consistency_num_blocks = ckpt_num_blocks
        args.use_inducing_attn = ckpt_use_inducing_attn
        args.num_inducing = ckpt_num_inducing
        args.num_attn_heads = ckpt_num_attn_heads
        args.inducing_after_block = ckpt_inducing_after_block
    else:
        args.use_v2_net = use_v2_net
        args.consistency_hidden_dim = consistency_hidden_dim
        args.consistency_num_blocks = consistency_num_blocks
        args.use_inducing_attn = False
        args.num_inducing = 128
        args.num_attn_heads = 4
        args.inducing_after_block = 0

    # 打印网络配置
    print(
        f"  尝试加载: use_v2_net={args.use_v2_net}, "
        f"hidden_dim={args.consistency_hidden_dim}, "
        f"num_blocks={args.consistency_num_blocks}, "
        f"use_inducing_attn={args.use_inducing_attn}"
    )

    model = ConsistencyFlowVAE(args).to(device)

    try:
        model.load_state_dict(state_dict, strict=True)
        print(f"  [OK] 成功加载模型")
    except RuntimeError as e:
        if auto_detect and 'size mismatch' in str(e):
            # 尝试使用 checkpoint 中保存的参数
            print(f"  [!] 参数不匹配，自动使用 checkpoint 中的参数...")
            print(f"  Checkpoint 参数: use_v2_net={ckpt_use_v2_net}, hidden_dim={ckpt_hidden_dim}, num_blocks={ckpt_num_blocks}")

            args.use_v2_net = ckpt_use_v2_net
            args.consistency_hidden_dim = ckpt_hidden_dim
            args.consistency_num_blocks = ckpt_num_blocks
            args.use_inducing_attn = ckpt_use_inducing_attn
            args.num_inducing = ckpt_num_inducing
            args.num_attn_heads = ckpt_num_attn_heads
            args.inducing_after_block = ckpt_inducing_after_block

            model = ConsistencyFlowVAE(args).to(device)
            model.load_state_dict(state_dict, strict=True)
            print(f"  [OK] 使用 checkpoint 参数加载成功")
        else:
            raise

    model.eval()
    return model, args


def evaluate_model(model, dataset, device, num_gen=None, num_real=None, latent_dim=256, batch_size=64, gen_batch_size=None, truncation=None, z_scale=1.0, z_source='flow', no_reparam=False, scale_mode='shape_sphere', train_compat=False, num_steps=1, use_fps=False, fps_factor=4, eval_norm='per_sample'):
    """
    评估模型 - 使用标准 1-NNA, MMD, COV 指标

    Args:
        num_gen: 生成样本数，None 或 <=0 表示与真实样本数相同
        num_real: 真实样本数，None 或 <=0 表示使用全部测试集
        truncation: 截断阈值，将 Flow z clamp 到 [-truncation, +truncation] (None=不截断)
        z_scale: z 放大系数，将 Flow 输出的 z 乘以该系数 (默认 1.0)
        z_source: z 的来源，'flow' 使用 Flow 采样，'encoder' 使用 Encoder 编码真实样本
        no_reparam: 是否禁用重参数化 (仅当 z_source='encoder' 时有效)，True=仅使用均值
        scale_mode: 归一化方式，需要与数据集一致
        train_compat: 是否使用与训练验证阶段一致的归一化方式
                      True: ref 双重归一化(scale_mode + unit_sphere)，gen 单次归一化(unit_sphere)
                      False: ref 和 gen 都只用 scale_mode 归一化一次
        num_steps: Consistency 采样步数 (默认: 1)
        use_fps: 是否使用 FPS 后处理 (默认: False)
        fps_factor: FPS 过采样倍率 (默认: 4，生成 N*4 个点再降采样到 N)
        eval_norm: 评估归一化方式:
                   'per_sample': 每个样本独立归一化 (Table 2)
                   'global': 全局归一化到 [-1,1]，所有样本共用一个 scale (Table 1)

    Returns:
        dict: 包含 1-NNA, MMD-CD, COV-CD
    """
    model.eval()
    results = {}

    # 确定样本数量
    if num_real is None or num_real <= 0:
        num_real = len(dataset)  # 使用全部测试集
    else:
        num_real = min(num_real, len(dataset))

    if num_gen is None or num_gen <= 0:
        num_gen = num_real  # 生成样本数与真实样本数相同

    if gen_batch_size is None or gen_batch_size <= 0:
        gen_batch_size = batch_size
    with torch.no_grad():
        # 获取真实样本（按顺序获取，不随机采样，保证可重复性）
        print(f"加载真实样本 ({num_real} 个, 已按 {scale_mode} 归一化)...")
        real_pcs = torch.stack([dataset[i]['pointcloud'] for i in range(num_real)]).to(device)

        # 确定生成点数 (如果开启 FPS，则生成更多点)
        target_num_points = real_pcs.shape[1]
        gen_num_points = target_num_points * fps_factor if use_fps else target_num_points

        # 生成样本
        print(f"生成样本 (z_source={z_source}, num_steps={num_steps})...")
        print(f"  generation batch size: {gen_batch_size}, metric batch size: {batch_size}")
        if use_fps:
            print(f"  [FPS 模式] 生成 {gen_num_points} 点 -> FPS 降采样到 {target_num_points} 点 (factor={fps_factor})")
        if truncation is not None:
            print(f"  使用截断采样: truncation={truncation}")
        if z_scale is not None and z_source == 'flow':
            print(f"  使用 z 放大: z_scale={z_scale}")

        gen_pcs_list = []
        sync_if_cuda(device)
        generation_start = time.perf_counter()

        if z_source == 'encoder':
            # 使用 Encoder 编码真实样本得到 z
            # 注意：训练时使用重参数化采样 z = μ + σ·ε，评估时也应保持一致
            if no_reparam:
                print("  使用 Encoder 编码真实样本 (禁用重参数化: z = μ)...")
            else:
                print("  使用 Encoder 编码真实样本 (重参数化采样: z = μ + σ·ε)...")

            # 如果 num_gen > num_real，需要重复使用真实样本
            for i in tqdm(range(0, num_gen, gen_batch_size), desc="Generating (Encoder Z)"):
                batch_num = min(gen_batch_size, num_gen - i)

                # 获取用于编码的真实样本（循环使用）
                batch_indices = [(i + j) % num_real for j in range(batch_num)]
                batch_real = real_pcs[batch_indices]

                # 通过 encoder 得到 z (重参数化采样，与训练一致)
                z_mu, z_logvar = model.encoder(batch_real)

                if no_reparam:
                    z = z_mu
                else:
                    # 重参数化采样: z = μ + σ·ε
                    z_std = torch.exp(0.5 * z_logvar)
                    eps = torch.randn_like(z_std)
                    z = z_mu + z_std * eps

                # 应用截断（可选）
                if truncation is not None:
                    z = torch.clamp(z, -truncation, truncation)

                # 生成点云 (如果 FPS 模式，生成更多点)
                gen_pcs = model.consistency.sample(gen_num_points, z, num_steps=num_steps)
                gen_pcs_list.append(gen_pcs)
        else:
            # 使用 Flow 采样 z（原有逻辑）
            for i in tqdm(range(0, num_gen, gen_batch_size), desc="Generating (Flow Z)"):
                batch_num = min(gen_batch_size, num_gen - i)
                w = torch.randn(batch_num, latent_dim, device=device)

                # 通过 flow 得到 z
                z = model.flow(w, reverse=True)

                # 应用 z_scale 放大
                if z_scale is not None:
                    z = z * z_scale

                # 应用截断
                if truncation is not None:
                    z = torch.clamp(z, -truncation, truncation)

                # 生成点云 (如果 FPS 模式，生成更多点)
                gen_pcs = model.consistency.sample(gen_num_points, z, num_steps=num_steps)
                gen_pcs_list.append(gen_pcs)

        sync_if_cuda(device)
        generation_time_sec = time.perf_counter() - generation_start
        gen_pcs = torch.cat(gen_pcs_list, dim=0)[:num_gen]  # 截断到 num_gen
        speed_sec_per_sample = generation_time_sec / max(num_gen, 1)
        speed_samples_per_sec = max(num_gen, 1) / max(generation_time_sec, 1e-12)
        print(
            f"生成耗时: {generation_time_sec:.6f} sec for {num_gen} samples "
            f"({speed_sec_per_sample:.6f} sec/sample, {speed_samples_per_sec:.6f} samples/sec)"
        )

        # FPS 后处理
        if use_fps:
            print(f"应用 FPS 后处理: {gen_pcs.shape[1]} -> {target_num_points} 点...")
            gen_pcs = farthest_point_sample(gen_pcs, target_num_points)
            print(f"  FPS 完成，最终点数: {gen_pcs.shape[1]}")

        # 归一化处理
        # 获取全局统计量 (用于 global_unit / global_bbox 模式)
        stats = dataset.stats if hasattr(dataset, 'stats') and dataset.stats is not None else {}
        global_std = stats.get('std', None)
        global_min = stats.get('global_min', None)
        global_max = stats.get('global_max', None)

        if eval_norm == 'global':
            # Table 1: 全局归一化 - ref 和 gen 共用一个全局 scale 映射到 [-1, 1]
            # ref_pcs 已在数据集加载时用 scale_mode 归一化，gen_pcs 是模型原始输出
            # 两者都在同一空间 (训练归一化空间)，统一做全局归一化
            print(f"[Table 1] 全局归一化到单位球: ref 和 gen 共用一个 scale...")
            real_pcs, gen_pcs = normalize_global_unit_sphere(real_pcs, gen_pcs)
        elif train_compat:
            # 与训练验证阶段一致的归一化方式：
            # - ref_pcs: 数据集已用 scale_mode 归一化，再用 unit_sphere 归一化 = 双重归一化
            # - gen_pcs: 只用 unit_sphere 归一化
            print(f"[train_compat] ref 双重归一化 ({scale_mode} + unit_sphere), gen 单次归一化 (unit_sphere)...")
            real_pcs = normalize_unit_sphere(real_pcs)
            gen_pcs = normalize_unit_sphere(gen_pcs)
        else:
            # 标准评估方式：ref 和 gen 都只用 scale_mode 归一化一次
            # 注意：ref_pcs 已在数据集加载时归一化，这里只归一化 gen_pcs
            print(f"对生成的点云进行归一化 (scale_mode={scale_mode})...")
            gen_pcs = normalize_point_clouds(gen_pcs, scale_mode, global_std=global_std, global_min=global_min, global_max=global_max)

        print(f"生成样本: {gen_pcs.shape}, 真实样本: {real_pcs.shape}")

        # =================================================================
        # 计算成对距离矩阵 (CD 和 EMD)
        # =================================================================
        print("\n计算成对 CD/EMD 距离矩阵...")

        # M_rs: ref vs sample (N_ref x N_sample)
        # 注意: _pairwise_EMD_CD_ 参数是 (sample, ref)，返回的是 (N_sample, N_ref)
        # 这里传入 (real_pcs, gen_pcs)，所以返回的是 (N_real, N_gen)
        print("  [1/3] Real vs Generated...")
        M_rs_cd, M_rs_emd = _pairwise_EMD_CD_(real_pcs, gen_pcs, batch_size, accelerated_cd=True, verbose=True)

        # 如果是 Encoder 模式且数量一致，计算 Paired CD/EMD
        if z_source == 'encoder' and num_gen == num_real:
            print("\n计算 Average Paired CD/EMD (逐样本重建误差)...")
            # M_rs_cd 是 (N_real, N_gen)，且由于生成顺序与真实样本顺序一致，对角线即为配对误差
            paired_cd = torch.diag(M_rs_cd)
            paired_emd = torch.diag(M_rs_emd)
            avg_paired_cd = paired_cd.mean().item()
            avg_paired_emd = paired_emd.mean().item()
            results['Average-Paired-CD'] = avg_paired_cd
            results['Average-Paired-EMD'] = avg_paired_emd
            print(f"  Average Paired CD: {avg_paired_cd:.6f}")
            print(f"  Average Paired EMD: {avg_paired_emd:.6f}")

            print("  10对样本生成的 paired CD/EMD:")
            for k in range(min(10, len(paired_cd))):
                print(f"    Sample {k}: CD={paired_cd[k].item():.6f}, EMD={paired_emd[k].item():.6f}")

        # M_rr: ref vs ref (N_ref x N_ref)
        print("  [2/3] Real vs Real...")
        M_rr_cd, M_rr_emd = _pairwise_EMD_CD_(real_pcs, real_pcs, batch_size, accelerated_cd=True, verbose=True)

        # M_ss: sample vs sample (N_sample x N_sample)
        print("  [3/3] Generated vs Generated...")
        M_ss_cd, M_ss_emd = _pairwise_EMD_CD_(gen_pcs, gen_pcs, batch_size, accelerated_cd=True, verbose=True)

        # =================================================================
        # 1. MMD-CD 和 COV-CD
        # =================================================================
        print("\n计算 MMD-CD 和 COV-CD...")
        mmd_cov_cd = lgan_mmd_cov(M_rs_cd.t())  # 转置: (N_sample x N_ref)

        results['MMD-CD'] = mmd_cov_cd['lgan_mmd'].item()
        results['COV-CD'] = mmd_cov_cd['lgan_cov'].item()

        # =================================================================
        # 2. MMD-EMD 和 COV-EMD
        # =================================================================
        print("计算 MMD-EMD 和 COV-EMD...")
        mmd_cov_emd = lgan_mmd_cov(M_rs_emd.t())  # 转置: (N_sample x N_ref)

        results['MMD-EMD'] = mmd_cov_emd['lgan_mmd'].item()
        results['COV-EMD'] = mmd_cov_emd['lgan_cov'].item()

        # =================================================================
        # 3. 1-NNA-CD (1-Nearest Neighbor Accuracy based on CD)
        # =================================================================
        print("计算 1-NNA-CD...")
        one_nn_cd = knn(M_rr_cd, M_rs_cd, M_ss_cd, k=1, sqrt=False)

        results['1-NNA-CD'] = one_nn_cd['acc'].item()
        results['1-NNA-CD-precision'] = one_nn_cd['precision'].item()
        results['1-NNA-CD-recall'] = one_nn_cd['recall'].item()

        # =================================================================
        # 4. 1-NNA-EMD (1-Nearest Neighbor Accuracy based on EMD)
        # =================================================================
        print("计算 1-NNA-EMD...")
        one_nn_emd = knn(M_rr_emd, M_rs_emd, M_ss_emd, k=1, sqrt=False)

        results['1-NNA-EMD'] = one_nn_emd['acc'].item()
        results['1-NNA-EMD-precision'] = one_nn_emd['precision'].item()
        results['1-NNA-EMD-recall'] = one_nn_emd['recall'].item()

        # 为了向后兼容，保留旧的键名
        results['1-NNA'] = results['1-NNA-CD']
        results['1-NNA-precision'] = results['1-NNA-CD-precision']
        results['1-NNA-recall'] = results['1-NNA-CD-recall']
        results['Generation-time-sec'] = generation_time_sec
        results['Speed-sec-per-sample'] = speed_sec_per_sample
        results['Speed-samples-per-sec'] = speed_samples_per_sec
        results['Num-generated'] = num_gen
        results['Generation-batch-size'] = gen_batch_size
        results['Metric-batch-size'] = batch_size

    return results


def print_results(results):
    """打印评估结果"""
    print("\n" + "=" * 70)
    print("标准评估结果 (CD 和 EMD 指标)")
    print("=" * 70)

    # Paired 指标（仅 encoder 模式）
    if 'Average-Paired-CD' in results:
        print("\n## Paired 重建误差 (仅 Encoder 模式)")
        print(f"  Average Paired CD:  {results['Average-Paired-CD']:.6f}")
        if 'Average-Paired-EMD' in results:
            print(f"  Average Paired EMD: {results['Average-Paired-EMD']:.6f}")

    # CD 指标
    print("\n## CD 指标 (Chamfer Distance)")
    print(f"  1-NNA-CD:  {results['1-NNA-CD']:.4f}  (接近 0.5 最佳)")
    print(f"  MMD-CD:    {results['MMD-CD']:.6f}  (越低越好)")
    print(f"  COV-CD:    {results['COV-CD']:.4f}  (越高越好)")
    print(f"    - Precision: {results['1-NNA-CD-precision']:.4f}")
    print(f"    - Recall:    {results['1-NNA-CD-recall']:.4f}")

    # EMD 指标
    print("\n## EMD 指标 (Earth Mover's Distance)")
    print(f"  1-NNA-EMD: {results['1-NNA-EMD']:.4f}  (接近 0.5 最佳)")
    print(f"  MMD-EMD:   {results['MMD-EMD']:.6f}  (越低越好)")
    print(f"  COV-EMD:   {results['COV-EMD']:.4f}  (越高越好)")
    print(f"    - Precision: {results['1-NNA-EMD-precision']:.4f}")
    print(f"    - Recall:    {results['1-NNA-EMD-recall']:.4f}")

    print("\n## 指标解释")
    print("  - 1-NNA = 0.5: 生成样本与真实样本无法区分 (理想)")
    print("  - 1-NNA > 0.5: 生成样本容易被识别 (质量/多样性不足)")
    print("  - 1-NNA < 0.5: 真实样本容易被识别 (过拟合)")
    print("  - MMD: 生成样本到最近真实样本的平均距离")
    print("  - COV: 被生成样本覆盖的真实样本比例")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='点云生成模型标准评估 (1-NNA, MMD-CD, COV-CD)')
    parser.add_argument('--ckpt', type=str, required=True, help='Checkpoint 路径')
    parser.add_argument('--dataset_path', type=str,
                       default=os.path.join(PROJECT_ROOT, 'data', 'shapenet.hdf5'))
    parser.add_argument('--num_gen', type=int, default=0, help='生成样本数 (0=与真实样本数相同)')
    parser.add_argument('--num_real', type=int, default=0, help='真实样本数 (0=使用全部测试集)')
    parser.add_argument('--batch_size', type=int, default=128, help='计算距离矩阵的批次大小')
    parser.add_argument('--gen_batch_size', type=int, default=0,
                        help='Generation batch size for speed timing (0=use --batch_size)')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default=None, help='输出报告路径 (JSON)')
    parser.add_argument('--seed', type=int, default=9988, help='随机种子 (默认: 9988，与原论文一致)')
    parser.add_argument('--truncation', type=float, default=None,
                        help='截断阈值，将 z clamp 到 [-truncation, +truncation] (None=不截断)')
    parser.add_argument('--z_scale', type=float, default=1.0,
                        help='z 放大系数，将 Flow 输出的 z 乘以该系数 (仅对 flow 模式有效，默认: 1.0)')
    parser.add_argument('--z_source', type=str, default='flow', choices=['flow', 'encoder'],
                        help='z 的来源: flow=从高斯噪声通过 Flow 采样, encoder=用 Encoder 编码真实样本 (默认: flow)')
    parser.add_argument('--no_reparam', action='store_true', help='禁用重参数化 (仅当 z_source=encoder 时有效)')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test', 'val'],
                        help='数据集划分 (默认: test)')
    # V1 网络参数（默认值）
    parser.add_argument('--use_v2_net', action='store_true', help='使用 V2 增强网络（默认: False 使用 V1）')
    parser.add_argument('--consistency_hidden_dim', type=int, default=256,
                        help='Consistency 隐藏维度（默认: 256 for V1, 512 for V2）')
    parser.add_argument('--consistency_num_blocks', type=int, default=3,
                        help='Consistency 残差块数（默认: 3 for V1, 6 for V2）')
    parser.add_argument('--auto_detect', action='store_true', default=True,
                        help='自动检测并使用 checkpoint 中的网络参数（默认: True）')
    parser.add_argument('--no_auto_detect', dest='auto_detect', action='store_false',
                        help='禁用自动检测，强制使用指定的网络参数')
    parser.add_argument('--scale_mode', type=str, default='shape_sphere',
                        choices=['shape_unit', 'shape_sphere', 'shape_bbox', 'global_unit', 'global_bbox'],
                        help='归一化方式 (默认: shape_sphere, global_bbox=全局统一归一化到[-1,1])')
    parser.add_argument('--train_compat', action='store_true',
                        help='使用与训练验证阶段一致的归一化方式 (ref 双重归一化, gen 单次 unit_sphere)')
    parser.add_argument('--num_steps', type=int, default=1,
                        help='Consistency 采样步数 (默认: 1, 可设为 2 进行两步采样)')
    # FPS 后处理参数
    parser.add_argument('--use_fps', action='store_true',
                        help='使用 FPS 后处理 (过采样后最远点采样，可改善 EMD 指标)')
    parser.add_argument('--fps_factor', type=int, default=4,
                        help='FPS 过采样倍率 (默认: 4，生成 N*4 个点再降采样到 N)')
    parser.add_argument('--eval_norm', type=str, default='per_sample',
                        choices=['per_sample', 'global'],
                        help='评估归一化方式: per_sample=每样本独立归一化(Table 2), global=全局归一化到[-1,1](Table 1)')
    parser.add_argument('--category', type=str, default='airplane',
                        help='ShapeNet 单类别 (默认: airplane；兼容旧用法)')
    parser.add_argument('--categories', type=str, default=None,
                        help='逗号分隔的多类别列表；传 checkpoint/ckpt/model 时继承 checkpoint args.categories')
    args = parser.parse_args()

    # 检查文件
    if not os.path.exists(args.ckpt):
        print(f"错误: Checkpoint 不存在: {args.ckpt}")
        return

    # 设置随机种子
    seed_all(args.seed)
    print(f"随机种子: {args.seed}")

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 加载模型（默认使用 V1 网络参数，失败时自动检测 checkpoint 参数）
    print(f"\n加载模型: {args.ckpt}")
    model, model_args = load_model(
        args.ckpt, device,
        use_v2_net=args.use_v2_net,
        consistency_hidden_dim=args.consistency_hidden_dim,
        consistency_num_blocks=args.consistency_num_blocks,
        auto_detect=args.auto_detect
    )

    # 加载数据集
    categories, categories_source = resolve_categories(args, model_args)
    print(f"评估类别来源: {categories_source}")
    print(f"评估类别: {categories}")
    print(f"加载数据集: {args.dataset_path} (split={args.split}, scale_mode={args.scale_mode})")
    dataset = ShapeNetCore(args.dataset_path, categories, split=args.split, scale_mode=args.scale_mode)
    print(f"数据集大小: {len(dataset)}")

    # 评估
    results = evaluate_model(
        model, dataset, device,
        num_gen=args.num_gen,
        num_real=args.num_real,
        latent_dim=model_args.latent_dim,
        batch_size=args.batch_size,
        gen_batch_size=args.gen_batch_size,
        truncation=args.truncation,
        z_scale=args.z_scale,
        z_source=args.z_source,
        no_reparam=args.no_reparam,
        scale_mode=args.scale_mode,
        train_compat=args.train_compat,
        num_steps=args.num_steps,
        use_fps=args.use_fps,
        fps_factor=args.fps_factor,
        eval_norm=args.eval_norm
    )

    # 打印结果
    print_results(results)

    # 保存报告
    if args.output:
        import json
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"报告已保存: {args.output}")


if __name__ == '__main__':
    main()
