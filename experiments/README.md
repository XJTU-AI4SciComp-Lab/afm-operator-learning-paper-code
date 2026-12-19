# Additional experiments

Run from the repository root after [installation](../README.md#installation). Use the same [datasets](../DATA.md) as Table 2. Each command trains and evaluates seeds 42, 43 and 44 unless specified otherwise. Select a GPU with `CUDA_VISIBLE_DEVICES` before launching.

```sh
python tools/prepare_data.py verify darcy
python tools/prepare_data.py verify navier_stokes
python -m afm train darcy --variant symmetric --seed 42
```

Use `--resume` to continue a queue from the latest checkpoints, including after the single run above. To score saved final weights, replace `train` with `evaluate` and omit `--resume`. Additional runs write to `outputs/experiments/<task>/<variant>/seed_<N>/`.

## Gates and spectral parameterization · Table 3

The independent-gate AFM in Table 3 and the four-expert AFM in Table 4 reuse the [main runs from Table 2](../README.md#reproduction). All other variants train independently.

| Variant | Change from the main model |
|---|---|
| `symmetric` | Share the analysis and synthesis gate |
| `fixed_rff` | Drive both trainable gates with fixed positional Fourier features |
| `nogate` | Set both multipliers to one |
| `reciprocal_exp_tanh` | Use reciprocal gates with bounded log amplitude |
| `reciprocal_exp` | Remove the bound on the log amplitude |
| `direct` | Keep independent gates and learn a separate complex matrix at each stored frequency |

The `direct` variant also changes the initialization and removes the Frobenius norm bound on the experts. Table 3 compares the two spectral parameterizations as a whole.

```sh
python -m afm train darcy --variant symmetric fixed_rff nogate reciprocal_exp_tanh direct --resume
python -m afm train navier_stokes --variant symmetric fixed_rff nogate reciprocal_exp_tanh direct --resume
```

Run the unbounded gates separately. A non-finite loss or forecast is recorded in `failure.json`. The queue continues to the next seed and exits with a nonzero status if any seed failed. In the paper, Darcy had one finite score (42), a training failure (43) and one unstarted run (44, excluded from the queue). The Navier–Stokes runs failed in evaluation (42, 43) or training (44).

```sh
python -m afm train darcy --variant reciprocal_exp
python -m afm train navier_stokes --variant reciprocal_exp
```

## Expert count · Table 4

On Darcy, four experts gave the lowest mean relative L² error among the five counts tested (1, 2, 4, 8 and 16). The command below trains the four remaining configurations.

```sh
python -m afm train darcy --variant experts_1 experts_2 experts_8 experts_16 --resume
```

## Single-frame forecasts · Table 2 note and Table 5

All three [configurations](../configs/transfer/navier_stokes.yaml) learn from the 19 consecutive frame pairs per trajectory. Evaluation starts at frame 10 and recursively predicts frames 11–20.

| Variant | Training grid | Pre-RMSNorm | Evaluation |
|---|---|---|---|
| `single_frame` | 64 × 64 | On | Native 64 × 64 |
| `transfer_afm` | 32 × 32 | Off | Native, direct and interpolated |
| `transfer_fno` | 32 × 32 | Off | Native, direct and interpolated |

For each transfer model, a single checkpoint supplies all three scores. Direct evaluation starts on the fine grid and preserves the training frequency scale. Interpolation resizes each completed coarse prediction by periodic bilinear interpolation.

```sh
python -m afm train navier_stokes --variant single_frame --resume
python -m afm train navier_stokes --variant transfer_afm transfer_fno --resume
```

## Results

Append `--reference` to read the archived [main](../results/reference.csv) and [additional](../results/experiments.csv) seed results without training. Without this flag the commands use local final evaluations only. For Table 3, insert `darcy` or `navier_stokes` after `summary` to select one task.

```sh
python -m afm summary --table 3
python -m afm summary --table 4
python -m afm summary --table single
python -m afm summary --table 5
```

The summaries report the mean and sample standard deviation of whole-field or whole-trajectory relative L². Table 5 uses unscaled errors. Other tables use errors multiplied by 1,000.

## Burgers baselines

The [14 retrained baselines](burgers/README.md) use seed 42 and a separate runner. Nine models are bundled with their licenses. Five require additional source files. The AFM result uses the three main runs.
