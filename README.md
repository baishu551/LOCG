# LOCG: Lightweight One-Step Consistency Generation for Point Clouds

LOCG studies the quality-efficiency boundary of one-step point-cloud generation. It separates latent shape modeling from point-space synthesis: Stage A learns a structured VAE-flow latent distribution, while Stage B freezes the encoder and flow prior and trains a lightweight latent-conditioned TrigFlow consistency generator. This repository is a presentation-oriented source snapshot of the Stage B training and evaluation components.

## Overview

- **One-step generation:** a point cloud is produced with one Stage B consistency-network evaluation.
- **Lightweight and spatial variants:** the point-wise MLP is the main low-resource operating point, while PVCNN is included for the spatial-capacity ablation.
- **Object-level synthesis:** the reported ShapeNet experiments generate 2,048 points per shape.

## Framework

<p align="center">
  <img src="assets/framework.png" alt="LOCG two-stage point-cloud generation framework" width="960">
</p>

The framework contains three main steps:

1. **Stage A: latent shape modeling.** A PointNet encoder and coupling-flow prior learn a structured latent representation with reconstruction supervision from a diffusion decoder.
2. **Stage B: lightweight consistency training.** The Stage A encoder and flow prior are frozen, and a latent-conditioned consistency generator is trained in point space.
3. **One-step inference.** A Gaussian latent sample is mapped through the inverse flow and decoded with one endpoint evaluation of the Stage B generator.

The current package includes the Stage B training entry scripts, evaluation stack, and an airplane checkpoint. Stage A training code is outside this initial release.

## Generation Results

<p align="center">
  <img src="assets/generation_results.png" alt="Representative LOCG airplane, car, and chair generations" width="760">
</p>

Representative independently generated samples from the category-specific models are shown for airplane, car, and chair. The gallery illustrates category-level shape preservation and visible within-category variation; it is not a paired comparison with reference shapes or a substitute for distributional metrics.

## Latent Interpolation

<p align="center">
  <img src="assets/interpolation.png" alt="Fixed-noise latent interpolation between airplane shapes" width="1100">
</p>

Each row interpolates between two airplane latent codes. One endpoint-noise realization is held fixed across all coefficients in a row, so the displayed geometric changes follow the selected latent path. These examples characterize only the shown paths and do not establish global latent-space smoothness.

## Repository Structure

```text
.
|-- assets/
|   |-- framework.png
|   |-- generation_results.png
|   `-- interpolation.png
|-- checkpoint/
|   `-- airplane.pt
|-- evaluation/
|   |-- evaluate/
|   |   |-- __init__.py
|   |   `-- evaluate.py
|   |-- StructuralLosses/
|   |-- pytorch_structural_losses/
|   |-- __init__.py
|   |-- evaluation_metrics.py
|   |-- POINTFLOW_LICENSE
|   `-- README.md
|-- models/
|   |-- encoders/
|   |   |-- __init__.py
|   |   `-- pointnet.py
|   |-- __init__.py
|   |-- common.py
|   |-- consistency.py
|   |-- flow.py
|   |-- pvcnn.py
|   `-- vae_flow_consistency.py
|-- utils/
|   |-- __init__.py
|   |-- dataset.py
|   |-- ema.py
|   |-- loss_emd_proxy.py
|   `-- misc.py
|-- tests/
|   `-- test_loss_emd_proxy.py
|-- train_main.py
|-- train_13class_ddp.py
|-- train_ablation_backbone.py
`-- README.md
```

| Path | Responsibility |
| --- | --- |
| `train_main.py` | Main Stage B training entry for category-specific experiments. |
| `train_13class_ddp.py` | Distributed Stage B training for the 13-category ShapeNet setting. |
| `train_ablation_backbone.py` | Controlled MLP/PVCNN and loss-ablation training entry. |
| `models/` | PointNet encoder, latent flow, consistency generator, and PVCNN components. |
| `utils/` | Dataset loading, SWD loss, logging/checkpoint utilities, and EMA support. |
| `tests/` | Focused regression tests for packaged release dependencies. |
| `evaluation/evaluate/evaluate.py` | Central generation-evaluation entry. |
| `evaluation/evaluation_metrics.py` | CD/EMD, 1-NNA, MMD, and COV metric implementations. |
| `checkpoint/airplane.pt` | Airplane checkpoint currently included in the local release package. |

## Repository Scope

This initial source snapshot contains the Stage B training entries, model and utility modules, the central evaluation stack, and the currently packaged airplane checkpoint. Stage A training, full experiment orchestration, environment installation, and complete reproduction recipes are not included in this presentation-focused package. The modified PointFlow evaluation sources retain their upstream MIT license under `evaluation/POINTFLOW_LICENSE`.
