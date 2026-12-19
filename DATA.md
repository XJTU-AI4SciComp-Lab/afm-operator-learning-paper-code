# Benchmark data

Paths in the table are relative to `data/`. Sample ranges use zero-based indexing and exclude the upper bound. For downloads and preparation commands, see the [README](README.md#datasets).

| Task | Prepared files | Training samples | Test samples |
|---|---|---|---|
| Darcy | `darcy/darcy_train_85.pt`, `darcy/darcy_test_85.pt` | First 1,000 fields from smooth1 | First 200 fields from smooth2 |
| Airfoil | `airfoil/NACA_Cylinder_X.npy`, `airfoil/NACA_Cylinder_Y.npy`, `airfoil/NACA_Cylinder_Q.npy` | `[0:1000]` | `[2290:2490]` |
| Pipe | `pipe/Pipe_X.npy`, `pipe/Pipe_Y.npy`, `pipe/Pipe_Q.npy` | `[0:1000]` | `[2110:2310]` |
| Navier–Stokes | `navier_stokes/NavierStokes_V1e-5_N1200_T20.mat` | `[0:1000]` | `[1000:1200]` |
| Burgers | `burgers/1D_Burgers_Sols_Nu0.001_41x256.hdf5` | `[0:9000]` | `[9000:10000]` |

**Darcy.** Take every fifth grid point along both axes of the 421 × 421 fields to obtain 85 × 85 grids. Store `coeff` as input `x` and `sol` as target `y`, both in float32. Fit normalization at each grid point using the training split.

AFM checks that each recognized Darcy file belongs to its configured split, even after renaming or repacking. For custom file pairs, AFM also checks that training and test samples share no identical input–solution pairs.

**Airfoil and Pipe.** The inputs are the mesh coordinates `X` and `Y`. Airfoil predicts Mach number (`Q[:, 4]`) on the original 221 × 51 mesh. Pipe predicts horizontal velocity (`Q[:, 0]`) on the original 129 × 129 mesh.

**Navier–Stokes.** The vorticity array `u` has shape `(1200, 64, 64, 20)`. Use frames 1–10 to forecast frames 11–20.

**Burgers.** Sample every fifth time step and every fourth spatial point from the original `(10000, 201, 1024)` tensor. Apply the same indices to the coordinate vectors. Each prepared trajectory has 41 frames and 256 spatial points. Use the initial frame to forecast the remaining 40.

File sizes, array shapes and SHA-256 checksums are listed in the [data manifest](data_manifest.json).
