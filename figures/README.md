# Figures 2–4

Run these optional scripts from the repository root. Each writes a PNG and a PDF outside the repository. Matplotlib is needed only for plotting.

```sh
python -m pip install "matplotlib>=3.7"
python -B figures/plot_fields.py     --out ../afm-plots
python -B figures/plot_temporal.py   --out ../afm-plots
python -B figures/plot_modulation.py --out ../afm-plots
```

**Figure 3** runs with NumPy and Matplotlib alone. It reads the archived mean spatial relative L² error at each forecast step from [temporal.csv](temporal.csv). Shading shows ±1 sample standard deviation across three AFM seeds. Each baseline uses one seed. Pass `--csv path/to/curves.csv` to plot a complete set of curves in the same format.

## Figures 2 and 4

These scripts run CPU inference on the [prepared datasets](../DATA.md) with trusted final `last.pt` checkpoints from the [main runs](../README.md#reproduction) and [additional experiments](../experiments/README.md). They default to `--seed 42` and `--runs outputs`.

| Figure | Required runs under `outputs/` for seed 42 |
|---|---|
| 2 | `darcy/main/seed_42`, `experiments/darcy/nogate/seed_42`, `experiments/darcy/fixed_rff/seed_42`, `airfoil/main/seed_42` |
| 4 | `darcy/main/seed_42`, `experiments/navier_stokes/single_frame/seed_42` |

By default, `--selection local` ranks 200 test cases using `evaluation/test_per_sample.csv` for static fields and `per_sample.csv` for single-frame forecasts. Ties follow ascending source index. When present, the accompanying `metrics.json` is checked against the run and mean error.

- **Figure 2** compares all three Darcy models on the sample with the largest error without modulation. Airfoil uses the largest AFM error over indices 2290–2489. All labels report full-mesh relative L² error, including the close-up of the wing.
- **Figure 4** uses the 75th percentile of Darcy errors and the 45th percentile of single-frame Navier–Stokes trajectory errors. The latter model takes frame 10 on the 64 × 64 grid with Pre-RMSNorm. The plots follow Fourier mode (3, 2) across layers, holding the channel fixed at 6 and 28, respectively.

Use `--selection paper` to evaluate your weights at the paper's fixed zero-based indices without ranking files. These are 61 and 2345 for Figure 2, and 67 and 1178 for Figure 4, in panel order.
