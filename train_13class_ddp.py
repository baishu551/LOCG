"""\
Consistency-Only Training (z from Encoder) + SWD - Multi-Class ShapeNet DDP

基于单类 SWD 版本修改，适配 13 类 ShapeNet-vol 训练：
1) 使用 encoder_flow_100000.pt（全类预训练 Encoder+Flow）
2) 训练 13 类 ShapeNet-vol 类别
3) 验证阶段：全局评估 + 按类别分组统计（COV、生成分布）

使用命令：
  torchrun --nproc_per_node=4 train_13class_ddp.py \
    --dataset_path ./data/shapenet.hdf5 \
    --pretrained ./logs_flow/FlowTrain_2026_02_15__11_44_38/encoder_flow_100000.pt
"""

import os
import argparse
from collections import Counter

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.tensorboard
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.nn.parallel import DistributedDataParallel as DDP

from utils.dataset import ShapeNetCore
from utils.misc import (
    seed_all, get_new_log_dir, get_logger, CheckpointManager,
    BlackHole, log_hyperparams,
)
from utils.ema import EMAModel
from models.vae_flow_consistency import ConsistencyFlowVAE

try:
    from utils.loss_emd_proxy import SWDLoss
except ImportError:
    raise ImportError("utils/loss_emd_proxy.py not found (SWDLoss required)")


# ShapeNet-vol 13 categories
SHAPENET_VOL_13 = [
    'airplane', 'bench', 'cabinet', 'car', 'chair',
    'monitor', 'lamp', 'speaker', 'rifle', 'sofa',
    'table', 'telephone', 'vessel',
]


# =========================
# Utils
# =========================


def str_list(s: str):
    return s.split(',')


def save_pointcloud(points, path):
    if torch.is_tensor(points):
        points = points.detach().cpu().numpy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(
            'ply\nformat ascii 1.0\nelement vertex {}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'end_header\n'.format(len(points))
        )
        for p in points:
            f.write(f'{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n')


class _DummyLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def _ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_distributed(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
        distributed = True
    else:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        distributed = False
    return distributed, device


def is_main_process(args) -> bool:
    return getattr(args, 'rank', 0) == 0


def ddp_barrier():
    if _ddp_is_initialized():
        dist.barrier()


def broadcast_object(obj, src=0):
    if _ddp_is_initialized():
        obj_list = [obj]
        dist.broadcast_object_list(obj_list, src=src)
        return obj_list[0]
    return obj


def infinite_dataloader(loader, sampler=None):
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def load_pretrained_weights(model, pretrained_path, logger):
    logger.info(f'Loading pretrained weights from {pretrained_path}...')
    checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint

    filtered_state = {}
    for key, value in state_dict.items():
        if key.startswith('encoder.') or key.startswith('flow.'):
            filtered_state[key] = value

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    logger.info(f'Loaded Encoder+Flow. Missing keys (Consistency): {len(missing)}, Unexpected: {len(unexpected)}')
    return model


def maybe_override_flow_args_from_pretrained(args, logger):
    """Adopt compatible settings from pretrained encoder+flow checkpoint."""
    pretrained_path = getattr(args, 'pretrained', None)
    if not pretrained_path or getattr(args, 'resume', None):
        return args

    try:
        checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    except Exception as e:
        logger.warning(f'Could not inspect pretrained args from {pretrained_path}: {e}')
        return args

    ckpt_args = checkpoint.get('args') if isinstance(checkpoint, dict) else None
    if ckpt_args is None:
        logger.info('Pretrained checkpoint has no saved args; using CLI flow config.')
        return args

    flow_keys = (
        'latent_dim',
        'latent_flow_depth',
        'latent_flow_hidden_dim',
        'flow_type',
        'coupling_num_layers',
    )
    for key in flow_keys:
        if hasattr(ckpt_args, key):
            old_val = getattr(args, key, None)
            new_val = getattr(ckpt_args, key)
            if old_val != new_val:
                logger.info(f'Override {key}: {old_val} -> {new_val} (from pretrained args)')
            setattr(args, key, new_val)

    if getattr(args, 'categories', None) is None and hasattr(ckpt_args, 'categories'):
        args.categories = list(getattr(ckpt_args, 'categories'))
        logger.info(f'Inherited categories from pretrained args: {args.categories}')

    if getattr(args, 'scale_mode', None) == parser.get_default('scale_mode') and hasattr(ckpt_args, 'scale_mode'):
        ckpt_scale_mode = getattr(ckpt_args, 'scale_mode')
        if ckpt_scale_mode != args.scale_mode:
            logger.info(f'Override scale_mode: {args.scale_mode} -> {ckpt_scale_mode} (from pretrained args)')
            args.scale_mode = ckpt_scale_mode
    return args


def to_float(v):
    return v.item() if torch.is_tensor(v) else float(v)


def normalize_unit_sphere(pcs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    center = pcs.mean(dim=1, keepdim=True)
    pcs0 = pcs - center
    radius = pcs0.norm(dim=2).amax(dim=1, keepdim=True)
    radius = radius.view(-1, 1, 1)
    return pcs0 / (radius + eps)


# =========================
# Train Wrapper
# =========================


class TrainWrapper(nn.Module):
    def __init__(self, core_model: ConsistencyFlowVAE, freeze_vae: bool = True, num_projections: int = 64):
        super().__init__()
        self.model = core_model
        self.freeze_vae = freeze_vae
        self.swd_loss_func = SWDLoss(num_projections=num_projections, p=2)

    def forward(self, x_0, lambda_fm: float, lambda_cd: float, lambda_dcd: float, lambda_swd: float):
        m = self.model

        if self.freeze_vae:
            with torch.no_grad():
                z_mu, z_log_var = m.encoder(x_0)
        else:
            z_mu, z_log_var = m.encoder(x_0)

        z_std_calc = torch.exp(0.5 * z_log_var)
        eps = torch.randn_like(z_std_calc)
        z = z_mu + eps * z_std_calc

        _loss_total_mean, loss_fm_mean, loss_cd_mean, _dcd, _rep, loss_per_sample, _x0_pred = (
            m.consistency.get_loss_conticom(
                x_0=x_0,
                context=z,
                lambda_fm=lambda_fm,
                lambda_cd=lambda_cd,
                lambda_dcd=lambda_dcd,
                reduction='none',
                t_sampling='high_t',
                t_min=0.3,
                fixed_noise=None,
                fixed_t=None,
            )
        )

        consistency_loss = loss_per_sample.mean()

        loss_swd_mean = torch.tensor(0.0, device=x_0.device)
        if lambda_swd > 0:
            loss_swd_mean = self.swd_loss_func(_x0_pred, x_0)

        total_loss = consistency_loss + lambda_swd * loss_swd_mean
        z_std_scalar = z.detach().std()

        return total_loss, loss_fm_mean, loss_cd_mean, loss_swd_mean, z_std_scalar


# =========================
# Args
# =========================


parser = argparse.ArgumentParser(description='Multi-Class ShapeNet Consistency Training + SWD (DDP)')

# VAE & Flow
parser.add_argument('--latent_dim', type=int, default=256)
parser.add_argument('--latent_flow_depth', type=int, default=14)
parser.add_argument('--latent_flow_hidden_dim', type=int, default=256)
parser.add_argument('--flow_type', type=str, default='original',
                    choices=['original', 'glow', 'glow_deep'],
                    help='Flow architecture type (must match pretrained checkpoint)')
parser.add_argument('--coupling_num_layers', type=int, default=4,
                    help='Residual MLP depth for glow_deep flow')
parser.add_argument('--residual', type=eval, default=True)

# ConTiCoM
parser.add_argument('--sigma_data', type=float, default=1.0)
parser.add_argument('--time_embed_dim', type=int, default=256)
parser.add_argument('--lambda_fm', type=float, default=2)
parser.add_argument('--lambda_scale', type=float, default=1.5)

parser.add_argument('--lambda_dcd', type=float, default=0.0)
parser.add_argument('--lambda_swd', type=float, default=300.0)
parser.add_argument('--swd_num_projections', type=int, default=64)

# CD schedule
parser.add_argument('--lambda_cd', type=float, default=500)
parser.add_argument('--lambda_cd_end', type=float, default=500)

parser.add_argument('--lambda_z', type=float, default=0.0)

# Training
parser.add_argument('--dataset_path', type=str, default='./data/shapenet.hdf5')
parser.add_argument('--categories', type=str_list, default=None,
                    help='comma-separated categories; if omitted, inherit from pretrained args when available')
parser.add_argument('--scale_mode', type=str, default='shape_unit')
parser.add_argument('--train_batch_size', type=int, default=128)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--weight_decay', type=float, default=0.001)
parser.add_argument('--max_grad_norm', type=float, default=1.0)
parser.add_argument('--max_iters', type=int, default=400000)

# EMA
parser.add_argument('--ema_decay', type=float, default=0.999)

# System
parser.add_argument('--seed', type=int, default=2024)
parser.add_argument('--logging', type=eval, default=True)
parser.add_argument('--log_root', type=str, default='./logs_consistency_ddp')
parser.add_argument('--device', type=str, default='cuda')

# Frequency
parser.add_argument('--val_freq', type=int, default=2000)
parser.add_argument('--save_freq', type=int, default=10000)
parser.add_argument('--log_freq', type=int, default=20)

parser.add_argument('--save_samples', action='store_true', default=True)
parser.add_argument('--pretrained', type=str,
                    default='./logs_flow/FlowTrain_2026_02_15__11_44_38/encoder_flow_100000.pt')
parser.add_argument('--resume', type=str, default=None)

# Freeze VAE
parser.add_argument('--freeze_vae', type=eval, default=True)
parser.add_argument('--vae_lr_scale', type=float, default=0.01)

# Rarity (disabled by default)
parser.add_argument('--use_rarity_loss_weight', action='store_true', default=False)
parser.add_argument('--rarity_boost', type=float, default=3.0)
parser.add_argument('--rarity_num_compare', type=int, default=100)
parser.add_argument('--rarity_cache_dir', type=str, default='./cache')

# Validation
parser.add_argument('--val_split', type=str, default='test')
parser.add_argument('--val_batch_size', type=int, default=256)
parser.add_argument('--metric_batch_size', type=int, default=256)
parser.add_argument('--val_num_samples', type=int, default=800)
parser.add_argument('--val_subset_seed', type=int, default=0)

args = parser.parse_args()


# =========================
# DDP init
# =========================


distributed, device = setup_distributed(args)
main = is_main_process(args)
seed_all(args.seed + (args.rank if distributed else 0))

try:
    torch.set_float32_matmul_precision('high')
except Exception:
    pass


# =========================
# Logging
# =========================


if main:
    log_dir = get_new_log_dir(args.log_root, prefix='SWD_13Class_')
else:
    log_dir = None

log_dir = broadcast_object(log_dir, src=0)
logger = get_logger('train', log_dir) if main else _DummyLogger()
writer = torch.utils.tensorboard.SummaryWriter(log_dir) if (main and args.logging) else BlackHole()
ckpt_mgr = CheckpointManager(log_dir) if main else None

samples_dir = os.path.join(log_dir, 'samples')
if main:
    os.makedirs(samples_dir, exist_ok=True)
    log_hyperparams(writer, args)

logger.info("=" * 60)
logger.info("DDP Training: Multi-Class ShapeNet + SWD")
logger.info("=" * 60)
logger.info(f"pretrained: {args.pretrained}")
logger.info(f"lambda_fm={args.lambda_fm}, lambda_cd={args.lambda_cd}->{args.lambda_cd_end}, lambda_swd={args.lambda_swd}")
args = maybe_override_flow_args_from_pretrained(args, logger)
if args.categories is None:
    args.categories = list(SHAPENET_VOL_13)
    logger.info(f'Using default categories: {args.categories}')
logger.info(f"categories: {args.categories}")
logger.info(f"scale_mode: {args.scale_mode}")
logger.info(f"flow_type={args.flow_type}, coupling_num_layers={args.coupling_num_layers}")
logger.info("=" * 60)


# =========================
# Dataset
# =========================


logger.info('Loading Dataset...')
train_dset = ShapeNetCore(args.dataset_path, args.categories, split='train', scale_mode=args.scale_mode)
logger.info(f"Train samples: {len(train_dset)}")

if distributed:
    train_sampler = DistributedSampler(train_dset, num_replicas=args.world_size, rank=args.rank, shuffle=True)
    shuffle = False
else:
    train_sampler = None
    shuffle = True

train_loader = DataLoader(
    train_dset, batch_size=args.train_batch_size, num_workers=args.num_workers,
    pin_memory=True, shuffle=shuffle, sampler=train_sampler, drop_last=True,
)
train_iter = infinite_dataloader(train_loader, sampler=train_sampler)

val_dset = ShapeNetCore(args.dataset_path, args.categories, split=args.val_split, scale_mode=args.scale_mode)
logger.info(f"Val samples ({args.val_split}): {len(val_dset)}")

# Log per-category counts
if main:
    from collections import defaultdict
    train_cate_counts = defaultdict(int)
    for item in train_dset.pointclouds:
        train_cate_counts[item['cate']] += 1
    val_cate_counts = defaultdict(int)
    for item in val_dset.pointclouds:
        val_cate_counts[item['cate']] += 1
    logger.info("Per-category sample counts:")
    for cate in sorted(train_cate_counts.keys()):
        logger.info(f"  {cate:15s}: train={train_cate_counts[cate]:5d}, val={val_cate_counts[cate]:4d}")


# =========================
# Model
# =========================


core_model = ConsistencyFlowVAE(args).to(device)
start_iter = 0
checkpoint = None

if args.resume:
    logger.info(f'Loading checkpoint from {args.resume}...')
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    state = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    core_model.load_state_dict(state, strict=True)
    if isinstance(checkpoint, dict) and 'others' in checkpoint and 'step' in checkpoint['others']:
        start_iter = int(checkpoint['others']['step'])
    elif isinstance(checkpoint, dict) and 'step' in checkpoint:
        start_iter = int(checkpoint['step'])
    else:
        start_iter = 0
    logger.info(f'Resumed from iter={start_iter}')
elif args.pretrained:
    core_model = load_pretrained_weights(core_model, args.pretrained, logger)

# Freeze VAE
if args.freeze_vae:
    logger.info('Freezing Encoder + Flow...')
    for p in core_model.encoder.parameters():
        p.requires_grad = False
    for p in core_model.flow.parameters():
        p.requires_grad = False
else:
    logger.info(f'Unfreezing Encoder + Flow (lr_scale={args.vae_lr_scale})')
    for p in core_model.encoder.parameters():
        p.requires_grad = True
    for p in core_model.flow.parameters():
        p.requires_grad = True

total_params = sum(p.numel() for p in core_model.parameters())
trainable_params = sum(p.numel() for p in core_model.parameters() if p.requires_grad)
logger.info(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")

train_module = TrainWrapper(
    core_model,
    freeze_vae=args.freeze_vae,
    num_projections=args.swd_num_projections
).to(device)

if distributed:
    ddp_model = DDP(train_module, device_ids=[args.local_rank], output_device=args.local_rank, broadcast_buffers=False)
else:
    ddp_model = train_module

ema = EMAModel(core_model.consistency.net, decay=args.ema_decay)
ema.to(device)
if args.resume and isinstance(checkpoint, dict) and 'others' in checkpoint and 'ema' in checkpoint['others']:
    ema.load_state_dict(checkpoint['others']['ema'])

if args.freeze_vae:
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, ddp_model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
else:
    optimizer = torch.optim.AdamW([
        {'params': core_model.encoder.parameters(), 'lr': args.lr * args.vae_lr_scale},
        {'params': core_model.flow.parameters(), 'lr': args.lr * args.vae_lr_scale},
        {'params': core_model.consistency.parameters(), 'lr': args.lr},
    ], weight_decay=args.weight_decay)

if args.resume and isinstance(checkpoint, dict) and 'others' in checkpoint and 'optimizer' in checkpoint['others']:
    try:
        optimizer.load_state_dict(checkpoint['others']['optimizer'])
    except Exception as e:
        logger.warning(f'Optimizer reset due to error: {e}')


# LR schedule
LR_START = args.lr
LR_END = 1e-5
DECAY_START = 300000
DECAY_END = 340000


def get_lr(it: int) -> float:
    if it <= DECAY_START:
        return LR_START
    if it <= DECAY_END:
        progress = (it - DECAY_START) / (DECAY_END - DECAY_START)
        return LR_START + (LR_END - LR_START) * progress
    return LR_END


def linear_schedule(it: int, start_val: float, end_val: float, total_iters: int) -> float:
    if total_iters <= 1:
        return end_val
    progress = min(max(it / total_iters, 0.0), 1.0)
    return start_val + (end_val - start_val) * progress


# =========================
# Validation (multi-class)
# =========================


@torch.no_grad()
def validate(it: int):
    """
    Multi-class validation:
    1. Global metrics: MMD-CD, COV-CD, 1-NNA, Gen-CD
    2. Per-category analysis: COV per category + generation distribution
    """
    core_model.eval()
    num_ref_total = len(val_dset)
    val_num_samples = int(getattr(args, 'val_num_samples', 800))
    num_ref = min(val_num_samples, num_ref_total)
    if num_ref == 0:
        return None
    metric_bs = int(getattr(args, "metric_batch_size", 64))

    # -----------------------------------------------------------------
    # 1) Load ref pointclouds + category labels
    # -----------------------------------------------------------------
    if _ddp_is_initialized():
        if main:
            ref_list = []
            ref_cates = []
            if num_ref < num_ref_total:
                g = torch.Generator()
                g.manual_seed(int(getattr(args, 'val_subset_seed', 0)))
                subset_idx = torch.randperm(num_ref_total, generator=g).tolist()[:num_ref]
                val_subset = Subset(val_dset, subset_idx)
            else:
                val_subset = val_dset
            vloader = DataLoader(
                val_subset, batch_size=args.val_batch_size,
                shuffle=False, num_workers=args.num_workers,
            )
            for batch in vloader:
                ref_list.append(batch["pointcloud"])
                ref_cates.extend(batch["cate"])
            ref_pcs = torch.cat(ref_list, dim=0).to(device, non_blocking=True)
            shape_t = torch.tensor(ref_pcs.shape, device=device, dtype=torch.long)
        else:
            shape_t = torch.zeros(3, device=device, dtype=torch.long)
            ref_cates = []

        dist.broadcast(shape_t, src=0)
        shape = (int(shape_t[0].item()), int(shape_t[1].item()), int(shape_t[2].item()))
        num_ref = shape[0]
        if not main:
            ref_pcs = torch.empty(shape, device=device, dtype=torch.float32)
        dist.broadcast(ref_pcs, src=0)
        ref_cates = broadcast_object(ref_cates, src=0)
    else:
        ref_list = []
        ref_cates = []
        vloader = DataLoader(
            val_dset, batch_size=args.val_batch_size,
            shuffle=False, num_workers=args.num_workers,
        )
        for batch in vloader:
            ref_list.append(batch["pointcloud"])
            ref_cates.extend(batch["cate"])
        ref_pcs = torch.cat(ref_list, dim=0).to(device, non_blocking=True)
        num_ref = int(ref_pcs.shape[0])

    R = int(ref_pcs.shape[0])

    # -----------------------------------------------------------------
    # 2) Deterministic latent w: rank0 generate + broadcast
    # -----------------------------------------------------------------
    if _ddp_is_initialized():
        if main:
            w_all = torch.randn(num_ref, args.latent_dim, device=device)
        else:
            w_all = torch.empty((num_ref, args.latent_dim), device=device, dtype=torch.float32)
        dist.broadcast(w_all, src=0)
        idx_local = torch.arange(args.rank, num_ref, args.world_size, device=device, dtype=torch.long)
        w_local = w_all.index_select(0, idx_local)
    else:
        idx_local = torch.arange(0, num_ref, device=device, dtype=torch.long)
        w_local = torch.randn(num_ref, args.latent_dim, device=device)

    # -----------------------------------------------------------------
    # 3) Generate samples + gather
    # -----------------------------------------------------------------
    gen_local = core_model.sample(w_local, num_points=ref_pcs.shape[1], num_steps=1)

    if _ddp_is_initialized():
        local_n = idx_local.numel()
        sizes = torch.tensor([local_n], device=device, dtype=torch.long)
        sizes_list = [torch.zeros_like(sizes) for _ in range(args.world_size)]
        dist.all_gather(sizes_list, sizes)
        sizes_cpu = [int(s.item()) for s in sizes_list]
        max_n = max(sizes_cpu) if sizes_cpu else local_n
        idx_pad = torch.full((max_n,), -1, device=device, dtype=torch.long)
        gen_pad = torch.zeros((max_n, gen_local.shape[1], 3), device=device, dtype=gen_local.dtype)
        idx_pad[:local_n] = idx_local
        gen_pad[:local_n] = gen_local
        idx_gather = [torch.empty_like(idx_pad) for _ in range(args.world_size)]
        gen_gather = [torch.empty_like(gen_pad) for _ in range(args.world_size)]
        dist.all_gather(idx_gather, idx_pad)
        dist.all_gather(gen_gather, gen_pad)
        if main:
            gen_pcs = torch.empty((num_ref, gen_local.shape[1], 3), device=device, dtype=gen_local.dtype)
            for r in range(args.world_size):
                n = sizes_cpu[r]
                if n <= 0:
                    continue
                ii = idx_gather[r][:n]
                gen_pcs[ii] = gen_gather[r][:n]
        else:
            gen_pcs = torch.empty((num_ref, gen_local.shape[1], 3), device=device, dtype=gen_local.dtype)
        dist.broadcast(gen_pcs, src=0)
    else:
        gen_pcs = gen_local

    # -----------------------------------------------------------------
    # 3.5) Normalize to unit sphere
    # -----------------------------------------------------------------
    ref_pcs = normalize_unit_sphere(ref_pcs)
    gen_pcs = normalize_unit_sphere(gen_pcs)
    gen_local = normalize_unit_sphere(gen_local)

    # -----------------------------------------------------------------
    # 4) Distributed pairwise CD matrices
    # -----------------------------------------------------------------
    from evaluation.evaluation_metrics import _pairwise_EMD_CD_, lgan_mmd_cov, knn

    def _rows_cd_matrix(a_pcs, b_pcs):
        M_cd, _ = _pairwise_EMD_CD_(a_pcs, b_pcs, metric_bs, accelerated_cd=True, verbose=False)
        return M_cd

    def _gather_rows_to_rank0(local_rows, row_idx, total_rows):
        C = int(local_rows.shape[1])
        if not _ddp_is_initialized():
            full = torch.empty((total_rows, C), device=device, dtype=local_rows.dtype)
            full[row_idx] = local_rows
            return full
        n_local = int(row_idx.numel())
        sizes = torch.tensor([n_local], device=device, dtype=torch.long)
        sizes_list = [torch.zeros_like(sizes) for _ in range(args.world_size)]
        dist.all_gather(sizes_list, sizes)
        sizes_cpu = [int(s.item()) for s in sizes_list]
        max_n = max(sizes_cpu) if sizes_cpu else n_local
        idx_pad = torch.full((max_n,), -1, device=device, dtype=torch.long)
        rows_pad = torch.full((max_n, C), float("nan"), device=device, dtype=local_rows.dtype)
        idx_pad[:n_local] = row_idx
        rows_pad[:n_local] = local_rows
        idx_gather = [torch.empty_like(idx_pad) for _ in range(args.world_size)]
        rows_gather = [torch.empty_like(rows_pad) for _ in range(args.world_size)]
        dist.all_gather(idx_gather, idx_pad)
        dist.all_gather(rows_gather, rows_pad)
        if main:
            full = torch.empty((total_rows, C), device=device, dtype=local_rows.dtype)
            for r in range(args.world_size):
                n = sizes_cpu[r]
                if n <= 0:
                    continue
                ii = idx_gather[r][:n]
                full[ii] = rows_gather[r][:n]
            return full
        return None

    real_row_idx = torch.arange(
        args.rank if _ddp_is_initialized() else 0,
        R, args.world_size if _ddp_is_initialized() else 1,
        device=device, dtype=torch.long,
    )
    gen_row_idx = torch.arange(
        args.rank if _ddp_is_initialized() else 0,
        num_ref, args.world_size if _ddp_is_initialized() else 1,
        device=device, dtype=torch.long,
    )
    real_local = ref_pcs.index_select(0, real_row_idx)
    gen_local_rows = gen_pcs.index_select(0, gen_row_idx)

    M_rs_local = _rows_cd_matrix(real_local, gen_pcs)
    M_rs_cd = _gather_rows_to_rank0(M_rs_local, real_row_idx, R)
    M_rr_local = _rows_cd_matrix(real_local, ref_pcs)
    M_rr_cd = _gather_rows_to_rank0(M_rr_local, real_row_idx, R)
    M_ss_local = _rows_cd_matrix(gen_local_rows, gen_pcs)
    M_ss_cd = _gather_rows_to_rank0(M_ss_local, gen_row_idx, num_ref)

    # -----------------------------------------------------------------
    # 5) Global metrics (rank0)
    # -----------------------------------------------------------------
    if main:
        mmd_cov = lgan_mmd_cov(M_rs_cd.t())
        mmd_cd = float(mmd_cov["lgan_mmd"].item())
        cov_cd = float(mmd_cov["lgan_cov"].item())
        one_nn = knn(M_rr_cd, M_rs_cd, M_ss_cd, k=1, sqrt=False)
        one_nna = float(one_nn["acc"].item())
        min_cd_per_gen, nearest_ref_idx = M_rs_cd.min(dim=0)
        gen_cd = float(min_cd_per_gen.mean().item())
        metrics_t = torch.tensor([mmd_cd, cov_cd, one_nna, gen_cd], device=device, dtype=torch.float32)
    else:
        metrics_t = torch.zeros((4,), device=device, dtype=torch.float32)

    if _ddp_is_initialized():
        dist.broadcast(metrics_t, src=0)
    mmd_cd, cov_cd, one_nna, gen_cd = [float(x) for x in metrics_t.tolist()]

    # -----------------------------------------------------------------
    # 6) Gen std
    # -----------------------------------------------------------------
    def _global_std(x):
        x_d = x.double()
        s, ss, c = x_d.sum(), (x_d * x_d).sum(), torch.tensor([x_d.numel()], device=device, dtype=torch.double)
        if _ddp_is_initialized():
            dist.all_reduce(s)
            dist.all_reduce(ss)
            dist.all_reduce(c)
        m = s / c
        return torch.sqrt(torch.clamp(ss / c - m * m, min=0)).float()

    gen_std_t = _global_std(gen_local)

    # -----------------------------------------------------------------
    # 7) Per-category analysis (rank0 only)
    # -----------------------------------------------------------------
    if main:
        # Global metrics log
        logger.info(
            f"[Validate] Iter {it}: "
            f"MMD-CD={mmd_cd:.6f}, COV={cov_cd:.4f}, 1NNA={one_nna:.4f}, Gen-CD={gen_cd:.6f} | "
            f"Gen-STD={gen_std_t.item():.4f}"
        )
        writer.add_scalar("val/mmd_cd", mmd_cd, it)
        writer.add_scalar("val/cov_cd", cov_cd, it)
        writer.add_scalar("val/1nna", one_nna, it)
        writer.add_scalar("val/gen_cd", gen_cd, it)
        writer.add_scalar("val/gen_std", gen_std_t.item(), it)

        # Per-category breakdown
        nearest_ref_idx_list = nearest_ref_idx.tolist()
        gen_assigned_cates = [ref_cates[idx] for idx in nearest_ref_idx_list]

        # Category distribution of generated samples
        gen_dist = Counter(gen_assigned_cates)
        ref_dist = Counter(ref_cates)
        unique_cates = sorted(set(ref_cates))

        logger.info(f"[Per-Category] {len(unique_cates)} categories:")
        per_cate_covs = []
        for cate in unique_cates:
            # Ref indices for this category
            ref_indices_cate = [i for i, c in enumerate(ref_cates) if c == cate]
            num_ref_cate = len(ref_indices_cate)

            # Gen count assigned to this category
            num_gen_cate = gen_dist.get(cate, 0)

            # COV for this category: how many ref samples of this category are covered
            covered_refs = set()
            for gi in range(num_ref):
                ri = nearest_ref_idx_list[gi]
                if ref_cates[ri] == cate:
                    covered_refs.add(ri)
            cov_cate = len(covered_refs) / num_ref_cate if num_ref_cate > 0 else 0.0
            per_cate_covs.append(cov_cate)

            gen_pct = 100.0 * num_gen_cate / num_ref if num_ref > 0 else 0.0
            ref_pct = 100.0 * num_ref_cate / num_ref if num_ref > 0 else 0.0

            logger.info(
                f"  {cate:15s}: COV={cov_cate:.3f}, "
                f"gen={num_gen_cate:4d}({gen_pct:5.1f}%), "
                f"ref={num_ref_cate:4d}({ref_pct:5.1f}%)"
            )

            writer.add_scalar(f"val_cate/cov_{cate}", cov_cate, it)
            writer.add_scalar(f"val_cate/gen_count_{cate}", num_gen_cate, it)

        avg_cate_cov = sum(per_cate_covs) / len(per_cate_covs) if per_cate_covs else 0.0
        logger.info(f"  {'Avg-COV':15s}: {avg_cate_cov:.3f}")
        writer.add_scalar("val/avg_cate_cov", avg_cate_cov, it)

        # Save sample point clouds
        if args.save_samples and gen_local.shape[0] > 0:
            save_pointcloud(gen_pcs[0], os.path.join(samples_dir, f"iter{it}_gen.ply"))
            save_pointcloud(ref_pcs[0], os.path.join(samples_dir, f"iter{it}_ref.ply"))

    return {
        "MMD-CD": mmd_cd,
        "COV-CD": cov_cd,
        "1-NNA": one_nna,
        "Gen-CD": gen_cd,
    }


# =========================
# Train loop
# =========================


logger.info('Start Training...')
if start_iter >= args.max_iters:
    raise SystemExit(0)

logger.info(f"Training from iter {start_iter + 1} to {args.max_iters}")

try:
    for it in range(start_iter + 1, args.max_iters + 1):
        ddp_model.train()
        if args.freeze_vae:
            core_model.encoder.eval()
            core_model.flow.eval()

        for pg in optimizer.param_groups:
            pg['lr'] = get_lr(it)
        current_lambda_cd = linear_schedule(it, args.lambda_cd, args.lambda_cd_end, args.max_iters)

        batch = next(train_iter)
        x = batch['pointcloud'].to(device, non_blocking=True)

        loss, loss_fm, loss_cd, loss_swd, z_std = ddp_model(
            x,
            float(args.lambda_fm),
            float(current_lambda_cd),
            0.0,
            float(args.lambda_swd),
        )

        optimizer.zero_grad(set_to_none=True)
        if torch.isnan(loss):
            if main:
                logger.error(f'NaN Loss at iter {it}!')
            ddp_barrier()
            continue

        loss.backward()
        clip_grad_norm_(ddp_model.parameters(), args.max_grad_norm)
        optimizer.step()
        ema.update(core_model.consistency.net)

        if main and (it % args.log_freq == 0):
            fm_l = args.lambda_fm * loss_fm
            cd_l = current_lambda_cd * loss_cd
            swd_l = args.lambda_swd * loss_swd

            sum_l = fm_l + cd_l + swd_l
            denom = sum_l.detach().abs() + 1e-12

            fm_pct = (fm_l / denom) * 100.0
            cd_pct = (cd_l / denom) * 100.0
            swd_pct = (swd_l / denom) * 100.0

            logger.info(
                f"Iter {it:06d} | Total: {to_float(loss):.4f} | "
                f"FM: {to_float(fm_l):.4f}({to_float(fm_pct):.0f}%) | "
                f"CD: {to_float(cd_l):.4f}({to_float(cd_pct):.0f}%) | "
                f"SWD: {to_float(swd_l):.4f}({to_float(swd_pct):.0f}%) | "
                f"lambda_cd: {current_lambda_cd:.1f}"
            )

            writer.add_scalar('train/total', to_float(loss), it)
            writer.add_scalar('train/fm_weighted', to_float(fm_l), it)
            writer.add_scalar('train/cd_weighted', to_float(cd_l), it)
            writer.add_scalar('train/swd_weighted', to_float(swd_l), it)
            writer.add_scalar('train/z_std', to_float(z_std), it)
            writer.add_scalar('train/lr', get_lr(it), it)

        if it % args.val_freq == 0:
            validate(it)
            ddp_barrier()

        if it % args.save_freq == 0:
            if main:
                opt_states = {
                    'optimizer': optimizer.state_dict(),
                    'ema': ema.state_dict(),
                    'step': it,
                }
                ckpt_mgr.save(core_model, args, 0, others=opt_states, step=it)
                logger.info(f'Checkpoint saved at iter {it}')
            ddp_barrier()

    # Final validation
    if main:
        logger.info("=" * 60)
        logger.info("Training complete! Final validation...")
    validate(args.max_iters)
    if main:
        logger.info("=" * 60)
    ddp_barrier()

except KeyboardInterrupt:
    if main:
        logger.info('Training Interrupted.')
    ddp_barrier()
