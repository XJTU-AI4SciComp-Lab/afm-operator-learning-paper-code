# Checkpoint results

All 15 final checkpoints were evaluated on the paper test sets with PyTorch 2.13.0 and an RTX 4060 Ti. Values are relative L2 errors × 1,000, reported as the mean ± sample standard deviation across three seeds.

| Task | Samples per seed | Paper runs | Re-evaluation |
|---|---:|---:|---:|
| Darcy | 200 | 3.331267 ± 0.001124 | 3.331267 ± 0.001124 |
| Airfoil | 200 | 4.930910 ± 0.456917 | 4.930909 ± 0.456919 |
| Pipe | 200 | 2.597338 ± 0.241614 | 2.597337 ± 0.241614 |
| Navier–Stokes | 200 | 25.330530 ± 1.275189 | 25.330485 ± 1.274856 |
| Burgers | 1,000 | 5.579787 ± 0.132561 | 5.579413 ± 0.132233 |
