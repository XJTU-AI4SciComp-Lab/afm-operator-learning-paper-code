# Adaptive Frame Modulation for Neural Operator Learning

**Chenhui Zhu and Fei Wang**

Official implementation of **Adaptive Frame Modulation (AFM)**. The [experiment configurations](configs/) reproduce the five AFM results in Table 2 of the paper.

## Overview

AFM adapts Fourier analysis and synthesis to each input field. Each block predicts two spatial gates from the hidden field and applies them pointwise, one before the forward FFT and the other after the inverse FFT.

For the moving-interface operators studied in the paper ($d = 1, 2, 3$), we prove that modulated Fourier spaces attain the optimal worst-case approximation rate $m^{-2/d}$ among interface-dependent linear output spaces of dimension at most $m$.

<p align="center">
  <img src="assets/afm.png" width="720" alt="Figure 1. Two spatial gates modulate a shared Fourier mode. Each residual AFM block combines analysis, spectral mixing, synthesis and a channel MLP.">
</p>

## Main results

Among the models in Table 2, AFM achieved the lowest mean relative L² error on **Darcy, Burgers and Navier–Stokes**. Its autoregressive forecast error was **37%** of the best baseline error on Burgers (OFormer) and **35%** on Navier–Stokes (LinearNO).

| Benchmark | Relative L² error × 10³ |
|---|---:|
| Darcy | **3.331 ± 0.001** |
| Airfoil | 4.931 ± 0.457 |
| Pipe | 2.597 ± 0.242 |
| Navier–Stokes | **25.331 ± 1.275** |
| Burgers | **5.580 ± 0.133** |

Each entry reports the mean ± sample standard deviation across seeds 42, 43 and 44. We average physical-space errors over test samples, scoring each forecast as a whole. AFM predicts 40 steps from the initial state on Burgers and frames 11–20 from frames 1–10 on Navier–Stokes.

[Per-seed results](results/reference.csv) · [Checkpoint verification](results/verification.md) · [Plot Figures 2–4](figures/README.md)

See [Additional experiments](experiments/README.md) for the single-frame forecast, gate and spectral ablations, expert counts, resolution transfer (Tables 3–5) and Burgers baselines.

## Installation

Install from the repository root with Python 3.10 or later.

```sh
python -m pip install -e .
```

Import the model with `from afm import AFMOperator`.

## Datasets

Download only the data for your task. The [data guide](DATA.md) lists the required files, sample splits and prediction targets.

| Task | Download | Preparation |
|---|---|---|
| `darcy` | [Darcy_421.zip](https://drive.google.com/file/d/1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf/view) | Extract both `piececonst_r421_N1024_smooth*.mat` files before conversion |
| `airfoil` | [Geo-FNO Airfoil](https://drive.google.com/drive/folders/1JUkPbx0-lgjFHPURH_kp1uqjfRn3aw9-) | Place the three NumPy files in `data/airfoil/` |
| `pipe` | [Geo-FNO Pipe](https://drive.google.com/drive/folders/1iOgLyfqGtXuZ25KHsDWIh_ZJAfO_HxMO) | Place the three NumPy files in `data/pipe/` |
| `navier_stokes` | [FNO Navier–Stokes](https://drive.google.com/file/d/1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5/view) | Extract `NavierStokes_V1e-5_N1200_T20.mat` to `data/navier_stokes/` |
| `burgers` | [PDEBench](https://darus.uni-stuttgart.de/api/access/datafile/268190) | Convert `1D_Burgers_Sols_Nu0.001.hdf5` |

Airfoil and Pipe use the first 1,000 samples for training and the last 200 for testing (`[2290:2490]` and `[2110:2310]`, respectively).

For Darcy or Burgers, run the corresponding command on the directory containing the raw files.

```sh
python tools/prepare_data.py darcy --raw-dir path/to/raw
python tools/prepare_data.py burgers --raw-dir path/to/raw
```

## Reproduction

Verify the data, train all three seeds and summarize the final test errors. Replace `darcy` with any task name from the dataset table.

```sh
python tools/prepare_data.py verify darcy
python -m afm train darcy
python -m afm summary darcy
```

Training evaluates each final checkpoint automatically. Run `python -m afm summary --reference` to view the paper’s results without training.

<details>
<summary>Single runs, checkpoints and output files</summary>

Use `python -m afm train darcy --seed 42` for a single run. Add `--resume` to continue from the latest checkpoint.

Run `python -m afm evaluate darcy --seed 42` to repeat evaluation. Add `--checkpoint path/to/last.pt` to score an external checkpoint separately.

- For a single run, read `relative_l2` in `outputs/<task>/main/seed_<N>/evaluation/metrics.json`.
- For Navier–Stokes, read `mean_joint_relative_l2` in `outputs/navier_stokes/seed_<N>/metrics.json`. Keep `per_sample.csv` alongside it for verification.

The summary checks the three seeds, the epoch 500 checkpoint, the test split and the forecast interval for temporal tasks.

</details>

## Environment

We trained each model on one NVIDIA GeForce RTX 5090 with Python 3.11.16 and PyTorch `2.11.0+cu128` in FP32, with AMP and TF32 disabled. See [pyproject.toml](pyproject.toml) for compatible dependency versions.

## License

The original AFM code is released under the [MIT License](LICENSE).
Third-party baseline implementations retain their [original licenses](experiments/burgers/licenses/). See the [source list](experiments/burgers/sources.json) for attribution.
