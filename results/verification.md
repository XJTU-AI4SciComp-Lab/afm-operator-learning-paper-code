# Checkpoint verification

The 15 final checkpoints were evaluated on Windows with PyTorch 2.13.0+cu130 and an RTX 4060 Ti. Each seed used the full paper test set. The package was installed from a separate checkout and run from outside its directory.

Means and sample standard deviations use the paper units (relative L2 × 1,000). The last column gives the largest absolute difference between a recomputed and archived **individual test error**, in unscaled relative L2 units.

| Task | Test samples per seed | Archived mean ± SD | Recomputed mean ± SD | Largest individual difference |
|---|---:|---:|---:|---:|
| Darcy | 200 | 3.331267 ± 0.001124 | 3.331267 ± 0.001124 | 6.98e-09 |
| Airfoil | 200 | 4.930910 ± 0.456917 | 4.930909 ± 0.456919 | 5.49e-07 |
| Pipe | 200 | 2.597338 ± 0.241614 | 2.597337 ± 0.241614 | 2.6e-07 |
| Navier–Stokes | 200 | 25.330530 ± 1.275189 | 25.330485 ± 1.274856 | 9.74e-05 |
| Burgers | 1,000 | 5.579787 ± 0.132561 | 5.579413 ± 0.132233 | 0.00112 |

For Burgers and Navier–Stokes, the last reported decimal can vary across runs on different hardware and software. For each seed, we selected the batch containing the largest individual difference and ran both the original and released implementations on the same GPU. Their full predicted fields matched exactly across all 96 Burgers trajectories and 12 Navier–Stokes trajectories in those batches.

Each of the five paper architectures completed a training update on real data. The four width-32 models used one field or trajectory per update in this check. The Navier–Stokes model used four trajectories and 40 windows. These checks cover the training path and final-checkpoint evaluation. Full 500-epoch retraining was outside this check.

All ten local dataset files matched the reference SHA-256 values. Darcy was also regenerated from the original MAT files and matched the archived arrays exactly. The Burgers conversion was checked on a fixture with the source dimensions, and all fields and coordinates of the prepared paper dataset were verified. The 7.7 GB raw Burgers file was not downloaded again for this check.
