# Data for the five AFM benchmarks

Install the package as described in the README. Prepare only the task you want to run. Paths below are relative to the AFM checkout. Keep the file names and the order of samples as supplied.

| Task | Files expected inside `data/` | Training samples | Paper test samples and target |
|---|---|---|---|
| Darcy | `darcy/darcy_train_85.pt`, `darcy/darcy_test_85.pt` | First 1,000 training fields | All 200 test solution fields |
| Burgers | `burgers/1D_Burgers_Sols_Nu0.001_41x256.hdf5` | `[0:9000]` | `[9000:10000]`, 40 predicted frames |
| Navier–Stokes | `navier_stokes/NavierStokes_V1e-5_N1200_T20.mat` | `[0:1000]` | `[1000:1200]`, frames 11–20 from frames 1–10 |
| Airfoil | `airfoil/NACA_Cylinder_X.npy`, `airfoil/NACA_Cylinder_Y.npy`, `airfoil/NACA_Cylinder_Q.npy` | `[0:1000]` | `[2290:2490]`, Mach number `Q[:,4]` |
| Pipe | `pipe/Pipe_X.npy`, `pipe/Pipe_Y.npy`, `pipe/Pipe_Q.npy` | `[0:1000]` | `[2110:2310]`, horizontal velocity `Q[:,0]` |

Sample slices are zero-based with an exclusive stop. The coordinate arrays in Airfoil and Pipe give the input mesh for each sample. Keep both coordinates and all target channels as downloaded.

## Darcy and Navier–Stokes

For Navier–Stokes, download `NavierStokes_V1e-5_N1200_T20.zip`, extract it, and place `NavierStokes_V1e-5_N1200_T20.mat` in `data/navier_stokes/`. Its vorticity array `u` has shape `(1200, 64, 64, 20)`. [Navier–Stokes archive](https://drive.google.com/file/d/1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5/view) · [FNO dataset collection](https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-)

For Darcy, download `Darcy_421.zip` and extract it. Find the directory containing both `piececonst_r421_N1024_smooth1.mat` and `piececonst_r421_N1024_smooth2.mat` and substitute its path for `path/to/darcy-files` below. [Darcy 421 archive](https://drive.google.com/file/d/1Z1uxG9R8AdAGJprG5STcphysjm56_0Jf/view) · [Upstream file list](https://github.com/xlliu2017/MgNO#smooth-darcy--navier-stokes-1e-5)

```sh
python tools/prepare_data.py darcy --raw-dir path/to/darcy-files
```

The converter takes every fifth grid point along both spatial axes to produce 85 × 85 fields. It stores `coeff` as `x` and `sol` as `y`, both float32. The training file contains 1,024 samples from smooth1. The test file contains the **first 200** samples from smooth2. The training loader fits pointwise normalization on its first 1,000 samples.

## Burgers

Download `1D_Burgers_Sols_Nu0.001.hdf5` from PDEBench and place it in a directory of your choice. The published MD5 is `44cb784d5a07aa2b1c864cabdcf625f9`. [Dataset record](https://doi.org/10.18419/DARUS-2986) · [Raw HDF5 download](https://darus.uni-stuttgart.de/api/access/datafile/268190)

```sh
python tools/prepare_data.py burgers --raw-dir path/to/pdebench-files
```

The input tensor is `(10000, 201, 1024)` in sample, time, space order. The converter takes time indices `0, 5, ..., 200` and spatial indices `0, 4, ..., 1020`. It slices the original coordinates at those same indices. The extra time coordinate after the last stored state is unused. Training supervises adjacent frames. Evaluation starts at the first frame and autoregresses through the remaining 40 frames.

## Airfoil and Pipe

In the Geo-FNO data collection, open `airfoil/naca/` and download the three files beginning with `NACA_Cylinder_` from the table above into `data/airfoil/`. These contain the original 221 × 51 meshes. [Airfoil data folder](https://drive.google.com/drive/folders/1JUkPbx0-lgjFHPURH_kp1uqjfRn3aw9-)

Open `pipe/` and download `Pipe_X.npy`, `Pipe_Y.npy` and `Pipe_Q.npy` into `data/pipe/`. These contain the original 129 × 129 meshes. If Google Drive bundles your selected files into a ZIP, extract those NPY files directly into the task directory. [Pipe data folder](https://drive.google.com/drive/folders/1iOgLyfqGtXuZ25KHsDWIh_ZJAfO_HxMO) · [Geo-FNO dataset documentation](https://github.com/neuraloperator/Geo-FNO#datasets)

## Verify the files

```sh
python tools/prepare_data.py verify darcy
python tools/prepare_data.py verify all
```

Use `all` when all five datasets are installed. Each command accepts `--data-dir` for checking an existing data directory. Training defaults to the checkout's `data/` directory.

The manifest records SHA-256 checksums of the files used for the paper. PyTorch and HDF5 versions can encode identical numerical arrays into different file bytes. For converted Darcy and Burgers files the verifier also checks every field, shape and dtype, including both Burgers coordinate vectors. The array fingerprints hash contiguous little-endian float32 values in sample order. Original NS and geometry files are checked byte for byte. A successful conversion verifies its output before publishing it. An existing valid file can be reused. [Data manifest](data_manifest.json)
