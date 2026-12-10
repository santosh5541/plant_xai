# Shortcut Learning in Lab-to-Field Plant Disease Detection Using Deep Learning Models

**Author:** Santosh Luitel, Department of Computer Science, University of South Dakota

Plant disease classifiers trained on lab photos (PlantVillage) score above 0.97 macro-F1 in the lab but only 0.18–0.34 on real field photos (PlantDoc). This project tests whether the models are learning the **background** instead of the **disease**, and whether forcing attention onto the leaf (background randomization or a Right-for-the-Right-Reasons (RRR) loss) helps in the field.

The project covers 6 ImageNet-pretrained models, 28 shared classes and 3 seeds, for a total of 134 training runs on a leakage-controlled split.

## Key results

| Finding | Number |
|---|---|
| Lab macro-F1 (all fine-tuned models) | 0.98 – 0.997 |
| Field macro-F1 (lab-only models) | 0.18 – 0.34 |
| Few-shot gain (10 field images / class) | +0.22 – +0.30, significant for all 6 models |
| Leaf-only accuracy drop vs. field F1 | Spearman ρ = −0.94, p = 0.005 |
| IG leaf attribution vs. field F1 | ρ = −0.09 (no relation) |
| Background randomization | −0.003 to +0.012 field F1, never significant |
| RRR | leaf attribution ↑ in all 6 models, field F1 ↓ in all 6 (significant for ConvNeXt-T in12k) |

**Main conclusion:** being right for the right reasons in the lab is neither necessary nor sufficient for field generalization.

## Repository structure

```
plant_xai/
├── 00_setup.ipynb          # install packages, check GPU, download both datasets
├── common.ipynb            # shared config (CFG), seeding, class map, leakage-safe split,
│                           # leaf masks, data loaders, training engine, XAI tools
├── 01_phase1.ipynb         # Phase 1: linear probe, baseline, strongaug, few-shot
├── 01_phase1_gpu2.ipynb    # Phase 1 worker for a second GPU job
├── 02_phase2.ipynb.ipynb   # Phase 2: shortcut diagnostics (bg-only, swap, leaf-only), Grad-CAM, IG
├── 03_phase3.ipynb.ipynb   # Phase 3: bgrand, RRR, both
├── 03_phase3_n2.ipynb      # Phase 3 extra worker
├── 03_phase3_n3.ipynb      # Phase 3 extra worker
├── 03_phase3_p2.ipynb      # Phase 3 training + ResNet-50 ablation + analysis
├── 04_stats.ipynb          # McNemar + paired bootstrap, Holm correction
├── run.sbatch              # SLURM script to run any notebook headless on a GPU node
├── requirements.txt        # Python packages (PyTorch versions pinned)
├── Luitel_Santosh_Project.pdf  # 4-page IEEE report
├── meta/                   # class map, PlantVillage splits, PlantDoc test / few-shot lists
├── results/                # per-run JSON metrics and summary CSVs (paper tables)
├── preds/                  # saved predictions (.npz) for every run
├── figures/                # all figures used in the paper and slides
└── logs/                   # SLURM logs and progress log
```

## Environment and package versions

Experiments were run on the University of South Dakota HPC cluster:

| Component | Version |
|---|---|
| GPU | NVIDIA Tesla V100-PCIE-32GB (1 GPU per job) |
| Python | 3.11.9 |
| PyTorch | 2.5.1 (CUDA 12.1 build, `+cu121`) |
| torchvision | 0.20.1 |
| timm, captum, grad-cam, imagehash, scikit-image, scikit-learn, scipy, opencv-python-headless, pandas, matplotlib, nbconvert | see `requirements.txt` |

Install:

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

To record the exact versions of your own environment for a rerun, run `pip freeze > requirements-lock.txt`.

## Datasets

Both datasets are downloaded automatically by `00_setup.ipynb` into `~/plant_xai/data/`:

| Dataset | Source | Used as |
|---|---|---|
| PlantVillage (color) | https://github.com/spMohanty/PlantVillage-Dataset | lab train / val / test (30,841 / 3,858 / 3,843) |
| PlantDoc | https://github.com/pratikkayal/PlantDoc-Dataset | field test (2,307) + few-shot pool (271) |

Only the 28 classes shared by both datasets are used. Near-duplicate PlantVillage photos (pHash distance ≤ 6 bits) are grouped and kept in the same split, so no leaf appears in both training and test. The exact splits used in the paper are saved in `meta/`.

## Reproducibility and random seeds

All randomness is seeded. See `set_seed()` and `make_loader()` in `common.ipynb`.

| What | Seed |
|---|---|
| Training runs | seeds **0, 1, 2** for every model × variant (`CFG['p1_seeds']`, `CFG['p3_seeds']`) |
| Python / NumPy / PyTorch / CUDA | `random.seed(s)`, `np.random.seed(s)`, `torch.manual_seed(s)`, `torch.cuda.manual_seed_all(s)` |
| cuDNN | `torch.backends.cudnn.deterministic = True`, `benchmark = False` (`CFG['deterministic'] = True`) |
| DataLoader shuffling | a seeded `torch.Generator` per run, plus `worker_init_fn` that seeds each worker |
| PlantVillage split and few-shot pool | `numpy.random.default_rng(0)`; the resulting splits are also saved in `meta/` |
| Bootstrap tests | 1,000 resamples, `default_rng(0)` |

Mixed precision (AMP) is enabled. GPU floating-point operations can still differ slightly between GPU types and driver versions, so a rerun on a different GPU may change the last decimal place. The saved predictions in `preds/` reproduce every number in the paper exactly.

## Training configuration

All fine-tuned runs share one protocol (`CFG` in `common.ipynb`):

| Setting | Value |
|---|---|
| Models (timm) | `resnet50`, `efficientnet_b0`, `convnext_tiny` (in12k), `convnext_tiny.fb_in1k`, `vit_base_patch16_224` (in21k), `vit_base_patch16_224.augreg_in1k` |
| Input | 224 × 224 RGB, ImageNet normalization |
| Optimizer | AdamW, lr 3e-5, weight decay 1e-4, cosine schedule |
| Batch size | 32 |
| Epochs | up to 15, early stopping (patience 4) on lab validation macro-F1 |
| Label smoothing / grad clip | 0.05 / 1.0 |
| Few-shot | 10 field images per class, oversampled ×5 |
| Background randomization | p_bg = 0.7 |
| RRR | λ = 1.0, 1 warm-up epoch, penalty every 4th batch |
| IG | 16 steps, 250 lab images |

## How to run

Run the notebooks in order. On the HPC, submit each one as a GPU job:

```bash
sbatch run.sbatch 00_setup.ipynb
sbatch run.sbatch 01_phase1.ipynb
sbatch run.sbatch 02_phase2.ipynb.ipynb
sbatch run.sbatch 03_phase3.ipynb.ipynb
sbatch run.sbatch 04_stats.ipynb
```

Every notebook first runs `common.ipynb`. Each run writes `results/<model>__<variant>__s<seed>.json` and `preds/<model>__<variant>__s<seed>.npz`. Finished runs are skipped and interrupted runs resume from their last checkpoint, so a notebook can be resubmitted safely. Several jobs can share the work through lock files (for example, `01_phase1_gpu2.ipynb` and `03_phase3_n2/n3.ipynb`).

Main outputs:
- `results/phase1_summary.csv`, `results/phase3_summary.csv`: Table I (lab and field macro-F1)
- `results/analysis_shortcut.json`, `results/phase2_correlation.csv`: Table II (shortcut diagnostics)
- `results/stats_tests.csv`: significance tests
- `figures/`: all figures

## Citation

```
S. Luitel, "Shortcut Learning in Lab-to-Field Plant Disease Detection Using Deep Learning Models,"
Department of Computer Science, University of South Dakota, 2026.
```
