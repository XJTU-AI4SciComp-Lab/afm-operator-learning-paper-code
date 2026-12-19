# Burgers baselines

These 14 runs reproduce the single-seed Burgers comparison and training costs.
Use the [main workflow](../../README.md) for AFM's three seeds. Run commands
from the project root with the same prepared Burgers data.

```bash
python -m pip install -e .
python -m pip install -r experiments/burgers/requirements.txt
python experiments/burgers/run.py --plan
python experiments/burgers/run.py --smoke --bundled
python experiments/burgers/run.py --train --bundled
```

`--plan` lists the runs without writing files. `--smoke` checks parameter counts
and runs one synthetic optimizer step per model on CPU without a dataset.
`--bundled` selects FNO, F-FNO, U-NO, LSM, Transolver, LNO, OFormer, MgNO and
U-Net. [sources.json](sources.json) records upstream revisions and hashes.
[licenses/](licenses/) contains the original notices (BSD-2-Clause for U-NO,
MIT for the other eight). U-Net also retains its original in-file notice.

## Five additional models

The pinned snapshots below lacked clear redistribution terms. Supply your own
authorized copies, preserving original bytes and filename case. Each
`local_file` in [sources.json](sources.json) has a source URL and SHA-256.
Extract `AM_FNO.py` from the linked NeurIPS supplement. Place the files in a
separate directory, here called `upstream`.

```text
upstream/
  amfno/     AM_FNO.py
  gnot/      mmgpt.py  mlp.py  utils.py
  hpm/       HPM_Irregular_Mesh.py  Embedding.py
  linearno/  LinearAttnNeuralOperator.py  Embedding.py
  mwt/       models.py  utils.py
```

```bash
python experiments/burgers/run.py --smoke --sources upstream
python experiments/burgers/run.py --train --sources upstream --resume
```

These commands select all 14 models. The runner checks every required file
before starting, then loads only selected definitions in memory. Alternatively,
`--sources` accepts a JSON mapping from each `local_file` to its path relative
to the JSON file. No upstream repository installation or network is needed.
HPM uses the included float32 basis generated once with
`onedim_spectral_meshes(256, 32)`. Recomputing eigenvectors can change their
signs and order, so the runner checks the original matrix hash.

## Running individual models

```bash
python experiments/burgers/run.py --train --models fno
python experiments/burgers/run.py --train --models fno --resume
python experiments/burgers/run.py --evaluate-only --models fno
python experiments/burgers/run.py --report
python -B -m unittest discover -s experiments/burgers/tests -t experiments
```

Each training or evaluation process uses the first visible CUDA device,
falling back to CPU. Set `CUDA_VISIBLE_DEVICES` or pass `--device` explicitly.
Use `--data` to override the prepared HDF5 path. `--resume` continues from
the last completed epoch and starts missing runs. Use `--experiment NAME`
to keep a separate output directory. `--report` rebuilds `summary.csv` and
`summary.json` from local runs under `outputs/burgers_baselines/` by default.

## Protocol

[configs/](configs/) fixes seed 42, the model settings and training schedule.
Normalize on trajectories 0–8999. Each batch of 32 trajectories contributes
all 40 adjacent state pairs per trajectory to one update. Train in FP32 for
500 epochs (141,000 updates) with AdamW, OneCycleLR peaking at 0.001, weight
decay 0.0001 and gradient clipping at 1.

The paper runs processed 128 pairs per forward pass for Transolver, 64 for
LinearNO and LNO, and 1,280 for the other 11 models. These are the defaults
shown by `--plan`. Gradients accumulate over the full batch before each update.
`--resume` keeps the chunk size stored in each checkpoint. An explicit
`--pair-chunk` overrides it for all selected models. LSM and U-Net
require all 1,280 pairs together for BatchNorm.

Roll out 40 steps from frame zero on trajectories 9000–9999. Average physical
relative L2 over trajectories, scoring all 40 predicted frames together.

[reference.csv](reference.csv) records the paper runs. Multiply `relative_l2`
by 1,000 for the comparison table. Count complex parameters as two real
scalars and divide training seconds by 500 for the cost table. The paper used
one RTX 5090 per run. Timings depend on hardware and execution settings.
