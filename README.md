# Adaptive Frame Modulation for Neural Operator Learning

This repository provides the official implementation of Adaptive Frame Modulation (AFM) for neural operator learning. It includes the model, training and evaluation code, and [configurations](configs/) for reproducing the five main AFM results in Table 2 of the paper.

## Environment

We trained each main AFM model on a single GPU using the following environment.

| Component | Specification |
|---|---|
| Python | 3.11.16 |
| PyTorch | `2.11.0+cu128` |
| GPU | NVIDIA GeForce RTX 5090 |
| Precision | FP32 |
| AMP | Disabled |
| TF32 | Disabled |

The [package requirements](pyproject.toml) list the supported dependency versions.

## Install

Run from the repository root with Python 3.10 or later.

```sh
python -m pip install -e .
```

Import the model with `from afm import AFMOperator`.

## Datasets

Download the files for your task. All paths are relative to the repository root.

| Task | Download | Required files | Local directory |
|---|---|---|---|
| Darcy | [Darcy_421.zip](https://drive.google.com/file/d/1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf/view) | `piececonst_r421_N1024_smooth1.mat`, `piececonst_r421_N1024_smooth2.mat` | Convert to `data/darcy/` |
| Airfoil | [Geo-FNO airfoil](https://drive.google.com/drive/folders/1JUkPbx0-lgjFHPURH_kp1uqjfRn3aw9-) | `NACA_Cylinder_X.npy`, `NACA_Cylinder_Y.npy`, `NACA_Cylinder_Q.npy` | `data/airfoil/` |
| Pipe | [Geo-FNO pipe](https://drive.google.com/drive/folders/1iOgLyfqGtXuZ25KHsDWIh_ZJAfO_HxMO) | `Pipe_X.npy`, `Pipe_Y.npy`, `Pipe_Q.npy` | `data/pipe/` |
| Navier–Stokes | [FNO Navier–Stokes ZIP](https://drive.google.com/file/d/1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5/view) | `NavierStokes_V1e-5_N1200_T20.mat` | `data/navier_stokes/` |
| Burgers | [PDEBench HDF5](https://darus.uni-stuttgart.de/api/access/datafile/268190) | `1D_Burgers_Sols_Nu0.001.hdf5` | Convert to `data/burgers/` |

For Airfoil and Pipe, we train on the first 1,000 samples and test on the last 200 samples of each complete dataset. The zero-based test ranges are `[2290:2490]` for Airfoil and `[2110:2310]` for Pipe.

Extract the Darcy and Navier–Stokes archives. For Darcy or Burgers, run the corresponding converter on the directory containing the raw files:

```sh
python tools/prepare_data.py darcy --raw-dir path/to/raw
python tools/prepare_data.py burgers --raw-dir path/to/raw
```

To check a dataset, run `python tools/prepare_data.py verify darcy` with your task name. The [data guide](DATA.md) gives the file layout, sample splits and target fields.

## Reproduce the results

Train and evaluate Darcy using the default paper seeds (42, 43 and 44). The summary checks that all three results use the epoch 500 checkpoint, the paper test split and, for temporal tasks, the full forecast.

```sh
python -m afm train darcy
python -m afm summary darcy
```

For a single run, use `python -m afm train darcy --seed N` and read `relative_l2` in `outputs/darcy/main/seed_<N>/evaluation/metrics.json`. To view the paper result without training, run `python -m afm summary darcy --reference`.

For other tasks, replace `darcy` with the task name. Each run saves a per-sample CSV alongside its metrics. For Navier–Stokes, keep both `metrics.json` and `per_sample.csv` in `outputs/navier_stokes/seed_<N>/`. The summary uses the CSV to verify the test indices, forecast frames and mean error.

Training evaluates each final checkpoint automatically. Use `--resume` to continue interrupted training. To evaluate a checkpoint again, run `python -m afm evaluate darcy --seed N`. Add `--checkpoint path/to/last.pt` to evaluate a different checkpoint separately.

## Benchmarks

| Task | Width / blocks | Batch | Test error × 1,000 |
|---|---:|---:|---:|
| `darcy` | 32 / 4 | 4 | 3.331 ± 0.001 |
| `airfoil` | 32 / 4 | 4 | 4.931 ± 0.457 |
| `pipe` | 32 / 4 | 4 | 2.597 ± 0.242 |
| `navier_stokes` | 48 / 8 | 4 | 25.331 ± 1.275 |
| `burgers` | 32 / 4 | 32 | 5.580 ± 0.133 |

Each entry is the mean ± sample standard deviation across the three paper seeds. The metric is physical-space relative L2 error, averaged over test samples. For Burgers and Navier–Stokes, each sample error covers the full forecast.

All models train for 500 epochs in FP32 using AdamW, weight decay `1e-4`, OneCycleLR with peak learning rate `1e-3`, and gradient clipping at 1. Burgers forecasts 40 steps from the initial state. Navier–Stokes uses frames 1–10 to forecast frames 11–20.

[Per-seed reference errors](results/reference.csv) · [Checkpoint results](results/verification.md)
