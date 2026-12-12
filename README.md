# Adaptive Frame Modulation for Neural Operator Learning

This repository implements AFM and the five AFM experiments in the paper's main benchmark table. Each task has a complete configuration in [configs/](configs/).

## Install

From the checkout, install the package in a Python 3.10+ environment with PyTorch. Use an editable installation so the commands can locate the checkout's data and configurations.

```sh
python -m pip install -e .
```

The archived Darcy, Airfoil, Pipe and Burgers runs used Python 3.11 and PyTorch 2.11 with CUDA 12.8. Training used FP32 with AMP and TF32 disabled.

## Datasets

Prepare only the task you want to run. Paths are relative to the checkout.

| Task | Download | Required files | Local directory |
|---|---|---|---|
| Darcy | [Darcy_421.zip](https://drive.google.com/file/d/1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf/view) | `piececonst_r421_N1024_smooth1.mat`, `piececonst_r421_N1024_smooth2.mat` | Convert to `data/darcy/` |
| Airfoil | [Geo-FNO airfoil](https://drive.google.com/drive/folders/1JUkPbx0-lgjFHPURH_kp1uqjfRn3aw9-) | `NACA_Cylinder_X.npy`, `NACA_Cylinder_Y.npy`, `NACA_Cylinder_Q.npy` | `data/airfoil/` |
| Pipe | [Geo-FNO pipe](https://drive.google.com/drive/folders/1iOgLyfqGtXuZ25KHsDWIh_ZJAfO_HxMO) | `Pipe_X.npy`, `Pipe_Y.npy`, `Pipe_Q.npy` | `data/pipe/` |
| Navier–Stokes | [FNO Navier–Stokes ZIP](https://drive.google.com/file/d/1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5/view) | `NavierStokes_V1e-5_N1200_T20.mat` | `data/navier_stokes/` |
| Burgers | [PDEBench HDF5](https://darus.uni-stuttgart.de/api/access/datafile/268190) | `1D_Burgers_Sols_Nu0.001.hdf5` | Convert to `data/burgers/` |

Extract the Darcy and Navier–Stokes ZIP archives. For Darcy and Burgers, replace `path/to/raw` with the directory containing the downloaded files. For the other three tasks, place the original files in the directory shown above.

```sh
python tools/prepare_data.py darcy --raw-dir path/to/raw
python tools/prepare_data.py burgers --raw-dir path/to/raw
```

Verify the files for your task before training. The [data guide](DATA.md) lists file checksums, preprocessing steps, sample ranges and target channels.

```sh
python tools/prepare_data.py verify burgers
```

## Train and evaluate

Task names are `darcy`, `airfoil`, `pipe`, `navier_stokes` and `burgers`. Training selects an available GPU or falls back to CPU. It evaluates the final checkpoint after epoch 500. For example, run one Burgers seed:

```sh
python -m afm train burgers --seed 42
```

Omit `--seed` to run seeds 42, 43 and 44. Run the following commands on a fresh task output directory to reproduce and summarize one main-table entry:

```sh
python -m afm train navier_stokes
python -m afm summary navier_stokes
```

To evaluate a completed run again, use `python -m afm evaluate burgers --seed 42`. You can also pass a final checkpoint explicitly:

```sh
python -m afm evaluate burgers --seed 42 --checkpoint path/to/last.pt
```

Results are written under `outputs/<task>/`. Each seed produces a metrics JSON and a CSV of per-sample test errors. To import the network, use `from afm import AFMOperator`.

## Paper protocol

| Task | Train / test | Model width / blocks | Training batch | Paper test |
|---|---:|---:|---:|---|
| Darcy | 1,000 / 200 | 32 / 4 | 4 fields | Predict the solution on an 85 × 85 grid |
| Airfoil | 1,000 / 200 | 32 / 4 | 4 fields | Predict Mach number on the last 200 meshes |
| Pipe | 1,000 / 200 | 32 / 4 | 4 fields | Predict horizontal velocity on the last 200 meshes |
| Navier–Stokes | 1,000 / 200 | 48 / 8 | 4 trajectories | Use frames 1–10 to forecast frames 11–20 autoregressively |
| Burgers | 9,000 / 1,000 | 32 / 4 | 32 trajectories | Predict 40 steps autoregressively from the first frame |

All five runs use AdamW, weight decay `1e-4`, OneCycleLR with peak learning rate `1e-3`, and gradient clipping at 1. Temporal tasks use one-step supervision during training. Each trajectory batch produces one optimizer update. The final checkpoint is taken after 141,000 updates for Burgers and 125,000 for each other task.

## Reference results

The table reports relative L2 error in physical units, multiplied by 1,000. For a temporal task, compute one relative L2 error over all forecast frames and spatial points of each trajectory. Average over test samples for each seed. Report the mean and sample standard deviation across the three seeds.

| Darcy | Airfoil | Pipe | Navier–Stokes | Burgers |
|---:|---:|---:|---:|---:|
| 3.331 ± 0.001 | 4.931 ± 0.457 | 2.597 ± 0.242 | 25.331 ± 1.275 | 5.580 ± 0.133 |

The [reference CSV](results/reference.csv) contains the unscaled per-seed means computed from the archived per-sample evaluations. Display the reference table or summarize all five tasks after evaluation:

```sh
python -m afm summary --reference
python -m afm summary
```

All 15 final checkpoints were re-evaluated on an RTX 4060 Ti. The [verification results](results/verification.md) give the differences from the archived runs, including the last-decimal changes for Burgers and Navier–Stokes.
