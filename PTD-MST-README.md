# PTD-MST: Topology-Shift-Aware Probabilistic Load Forecasting via Physical-Constrained Dynamic Graphs and Multi-Scale State-Space Modeling

Official PyTorch implementation of **PTD-MST**, a lightweight probabilistic spatio-temporal load forecasting framework designed for power grids under partial metering and topology shifts.

## Overview

**PTD-MST** combines physical grid topology with multi-scale temporal state-space filtering and low-rank cross-time probabilistic forecasting:

- **Multi-Scale Diagonal State-Space Encoder (`MultiscaleEncoder`, `DiagonalStatePool`)**: Pools nodal load histories across multiple temporal patch scales (default `scales=(1, 4, 16)`) using closed-form learnable diagonal exponential decay filters, fused with recent-window multi-head self-attention (last 16 steps). *(Note: implemented as a lightweight diagonal state-space-style filter rather than an official Mamba kernel.)*
- **Physical-Constrained Dynamic Graph (`DynamicGraph`)**: Restricts message passing to top-`k` candidate neighbors (default `12`) formed from reduced physical corridors and two-hop neighborhoods, fusing fixed inverse-hop electrical propagation with gated attention-based statistical coupling.
- **Low-Rank Cross-Time Probabilistic Head (`PTDMST`, `Forecast`)**: Predicts a seasonal-anchored forecast mean, independent marginal scale, and low-rank cosine-basis temporal covariance factors (`rank=4`) to capture ramp and accumulated-transfer dependence without materializing a dense space-time covariance matrix.
- **Transfer-Projection Supervision & Diagnostics (`load_projections`, `projection_diagnostic`)**: Supports optional paired linear supply-assignment projections (`--projections`) trained with projected Gaussian CRPS and audited via span-residual and conditional variance error bounds.
- **Split Conformal Interval Calibration (`calibrate`)**: Applies finite-sample split conformal calibration on a dedicated chronological calibration split (`cal`) to deliver distribution-free prediction intervals at nominal level `1 - alpha`.

## Repository Structure

```text
.
├── main.py                       # CLI entry point for training, calibration, and evaluation
├── model.py                      # PTD-MST architecture, low-rank Forecast head, CRPS, and projection diagnostic
├── train.py                      # Training loop, validation seasonal blending, conformal calibration, and metrics
├── data_util.py                  # Offline loaders for 4 grid benchmarks, reduced physical graph, and windowing
```

## Requirements

- Python 3.10+
- PyTorch 2.x (CUDA optional; automatic CPU/GPU detection)
- NumPy
- Pandas

Install dependencies via `pip`:

```bash
pip install torch numpy pandas
```

## Dataset Preparation

All data loaders run completely **offline** (no network access required). By default, `data_util.py` expects local datasets under `../dataset` relative to the code directory (overridable via `--data-root /path/to/dataset`):

```text
dataset/
├── SimBench/
│   └── 1-MV-rural--0-sw/         # or 1-MV-urban--0-sw/
│       ├── Load.csv
│       ├── LoadProfile.csv
│       ├── Line.csv
│       ├── Switch.csv
│       └── Transformer.csv
├── Grid2Op/
│   └── l2rpn_case14_sandbox.tar.bz2   # or extracted grid.json + chronics/<id>/
├── RTS-GMLC/
│   ├── REAL_TIME_regional_Load.csv
│   ├── bus.csv
│   └── branch.csv
└── Zenodo/                       # CINELDI hourly metered distribution buses
    ├── bus.csv
    ├── branch.csv
    └── *.txt
```

### Benchmark Presets & Chronological Splits

All datasets use leakage-free chronological target splits (**65% train / 10% val / 10% cal / 15% test**) with z-score standardization fitted strictly on the training split. Physical adjacency matrices are constructed by reducing unobserved intermediate buses into inverse-hop corridor weights.

| Dataset Key | Benchmark | Interval | Unit | Default Lookback / Horizon | Stride | Seasonal Period |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `simbench` | SimBench (`1-MV-rural--0-sw` / `1-MV-urban--0-sw`) | 15 min | MW | 96 / 96 | 4 | 96 |
| `grid2op` | Grid2Op Case14 (default chronic `0484`) | 5 min | MW | 96 / 96 | 12 | 0 |
| `rts-gmlc` | RTS-GMLC Real-Time Regional Load | 5 min | MW | 96 / 96 | 12 | 0 |
| `cineldi` | CINELDI Hourly Metered Buses | 60 min | kWh | 96 / 96 | 1 | 24 |

## Quick Start

### 1. Smoke Test (All Datasets)

Run a fast end-to-end verification (2 epochs, up to 96 windows per split):

```bash
python main.py --dataset all --smoke
```

### 2. Full Training & Evaluation

Train and evaluate across all four benchmarks with default settings (30 epochs, early stopping patience 6, CUDA AMP enabled when available):

```bash
python main.py --dataset all --data-root ../dataset --output ./runs
```

Run a single dataset with custom horizon and multi-scale patch sizes:

```bash
python main.py \
  --dataset simbench \
  --simbench-case 1-MV-rural--0-sw \
  --lookback 96 \
  --horizon 192 \
  --epochs 30 \
  --width 32 \
  --rank 4 \
  --neighbours 12 \
  --scales 1 4 16 \
  --alpha 0.2
```

### 3. Transfer-Projection Training & Diagnostic (Optional)

Provide a pre-audited `.npz` archive containing `nodes`, `train`, `val`, and `test` projection tensors of shape `(P, horizon, N)` for a single dataset:

```bash
python main.py \
  --dataset simbench \
  --horizon 96 \
  --projections /path/to/projections.npz \
  --transfer-weight 0.3 \
  --select-transfer \
  --variance-noise 0.0 \
  --variance-radius 1.0
```

### 4. Core Ablation Suite

Run all four architectural ablations across all 4 datasets and 5 horizons (`48, 96, 192, 336, 720`; 80 runs total, no CLI arguments):

```bash
python run_dataset_abalation_all.py
```

The four ablation variants evaluated are:

| Variant | Override | Description |
| :--- | :--- | :--- |
| `w-o-PT` | `use_physical_graph=False` | Removes physical topology message passing |
| `w-o-DG` | `use_dynamic_graph=False` | Removes dynamic attention-based statistical graph coupling |
| `w-o-MS` | `use_multiscale=False` | Collapses multi-scale encoder `(1, 4, 16)` to single scale `(1,)` |
| `w-o-Prob` | `probabilistic=False, crps_weight=0.0` | Disables probabilistic scale/factor head and Gaussian CRPS loss |

## Key CLI Arguments (`main.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--dataset` | `all` | Target dataset: `all`, `simbench`, `grid2op`, `rts-gmlc`, or `cineldi` |
| `--data-root` | `../dataset` | Root directory containing local grid benchmarks |
| `--output` | `./runs` | Output root for timestamped run artifacts |
| `--simbench-case` | `1-MV-rural--0-sw` | SimBench grid case (`1-MV-rural--0-sw` or `1-MV-urban--0-sw`) |
| `--grid-scenario` | `0484` | Grid2Op chronic ID |
| `--device` | `auto` | Compute device: `auto`, `cpu`, or `cuda` |
| `--smoke` | `False` | Fast smoke run (2 epochs, max 96 windows per split) |
| `--epochs` | `30` (`2` if `--smoke`) | Maximum training epochs |
| `--lookback` / `--horizon` | Preset (`96` / `96`) | Input window length and forecast horizon |
| `--stride` / `--batch` | Preset / `8` | Sliding window stride and mini-batch size |
| `--width` | `32` | Latent channel width (must be divisible by 4) |
| `--rank` | `4` | Low-rank cross-time covariance factor rank |
| `--neighbours` | `12` | Maximum candidate neighbors per bus in `DynamicGraph` |
| `--scales` | `1 4 16` | Multi-scale patch sizes for `MultiscaleEncoder` |
| `--lr` / `--weight-decay` | `1e-3` / `1e-4` | AdamW learning rate and weight decay |
| `--patience` / `--seed` | `6` / `2026` | Early-stopping patience and random seed |
| `--alpha` | `0.2` | Miscoverage level for split conformal calibration (`1 - alpha` coverage) |
| `--mse-weight` / `--mae-weight` / `--crps-weight` | `1.0` / `0.2` / `0.1` | Loss weights for MSE, MAE, and Gaussian CRPS |
| `--no-amp` | `False` | Disable CUDA FP16 mixed precision |

## Outputs

Each invocation of `main.py` creates a timestamped directory under `runs/<YYYYMMDD-HHMMSS-ffffff>/`:

- `<dataset>/best.pt`: Best validation checkpoint, normalization statistics (`offset`, `scale`), conformal `interval_multiplier`, and seasonal blend metadata.
- `<dataset>/metrics.json`: Full configuration, parameter count, epoch logs, normalized & physical-unit `MAE` / `MSE` / `RMSE`, persistence baselines, `crps`, calibrated `coverage`, `interval_width`, runtime, and peak CUDA memory.
- `<dataset>/projection_diagnostic.json`: Span residuals and conditional variance error bounds (generated when `--projections` is provided).
- `summary.json`: Combined summary across all executed datasets.

