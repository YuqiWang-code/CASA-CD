# CASA-CurvedTriOp / Run1

`protocol`: `casa_curved_triop_run1_v1`

Two datasets (`SYSU-CD-256`, `LEVIR-CD-256`) × four arms, single seed **2334**,
`--selection-split val`, test threshold 0.5.  The two `ALL` jobs must finish
before any other arm starts; on the single authorized physical GPU **1**, at
most **two slots** run concurrently (`MINOR_GPUS=1 MINOR_SLOTS=2`, inherited
from Run7).

## Arms (2×2 factorial)

| arm | retrieval (HRA) | TAR | parallel curved front-end | decoder |
|---|---|---|---|---|
| `ALL` | `--module manifold --prototype-pooling lorentz` | `cg_curved_all` | yes, all four scales | `reparam` (DCR) |
| `NO_CURVED` | `--module manifold --prototype-pooling lorentz` | `cg` | no (module is `ChangeGateTARStage`) | `reparam` |
| `NO_HRA` | `--module none` | `cg_curved_all` | yes, all four scales | `reparam` |
| `NO_BOTH` | `--module none` | `cg` | no | `reparam` |

All arms: MobileNetV2 encoder, `--support mass`, `--context-heads 1`,
`--decoder-variant reparam`, `--head euc`, `--detail-head` off,
`--edge-weight 0`, no auxiliary head, no retrieval write-back.

`cg_curved_all` keeps all four `ChangeGateTARStage` blocks and attaches one
parallel `CurvedTARStage` front-end per scale; a single learnable sigmoid gate
per scale (initial logit `-4.0`, i.e. gate ≈ 0.018) mixes the pre-block streams
before the single shared `RepLocalBlock` and mixes the delta streams before
coarse-to-fine evidence propagation (one gate keeps the no-HRA arm free of an
unused gate parameter).  The curved
operator uses three hyperbolic branches T/S/H (`TSH`), uniform attention,
ordered cyclic holonomy, per-group learnable curvature `s_g` (clamped to
`[1e-3, 4.0]`, initialised from the per-dataset train-split Q95 calibration).
It is a foldable geometric reparameterization: the three curved linear mixing
branches fold at deployment, but the geometry (`L̄`, parallel transport,
holonomy) still runs at inference.  This is not a zero-cost plain-conv fold.

## Data and initialization

- Data root: `/share_datasets/CD/{SYSU-CD-256,LEVIR-CD-256}` (train/val/test lists).
- GPU1 memory: measured training peak reserved (batch 32, 256x256) is ALL
  15760 MiB, NO_CURVED 12198 MiB, NO_HRA 12870 MiB, NO_BOTH 9244 MiB; with the
  CUDA context, two ALL jobs cannot co-reside on the 32607 MiB GPU1.  The
  reservations (ALL 17000, NO_CURVED 13500, NO_HRA 14000, NO_BOTH 10500) make
  the ALL-first barrier run ALL jobs one at a time, then pair the remaining
  six jobs two-wide.  (An initial 15500 MiB ALL reservation allowed the two
  ALL jobs to start together and the LEVIR ALL job OOMed; the run was cleaned
  and relaunched with the measured reservations.)
- Initial encoder: `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`.
- Both datasets are initialized from the pretrained MobileNetV2 only (no
  cross-dataset warm start).
- Q95 curvature calibration (`calibrate_curved.py`, train split, 1024 pairs)
  is produced by `prepare.py` for each dataset at `ROOT/scales/<dataset>.json`
  and passed to `ALL` and `NO_HRA`.

## Parameter budgets (measured locally, torch 2.9.0+cpu)

| arm | trainable | deploy after `switch_to_deploy()` |
|---|---:|---:|
| `ALL` | 2,244,534 | 2,194,403 |
| `NO_CURVED` | 2,111,283 | 2,061,664 |
| `NO_HRA` | 2,226,712 | 2,176,581 |
| `NO_BOTH` | 2,093,461 | 2,043,842 |

Budgets are counts of parameters. Training: 40,000 steps,
batch 32, AdamW grouped as Run7, cosine schedule, validation every 2,000 steps,
best-val checkpoint selection. Deployment fold is verified on-device by
`prepare.py` (max abs diff ≤ 2e-4 for the four outputs, no-op control guard,
replaced-layer gradients, per-image TP/FP/FN on test).

## Scheduling

`pipeline.py` runs jobs from `config.JOBS` (arm-major, ALL first):

1. Only `ALL` jobs may be dispatched until **both** datasets have a complete
   `TEST RESULTS` block; ablations wait at the barrier even on `--resume`.
2. Within the eligible set, two slots are filled on physical GPU 1 if the
   measured free memory minus 1024 MiB headroom can hold the arm's reservation
   (`ALL` 15500, `NO_CURVED` 13000, `NO_HRA` 15500, `NO_BOTH` 10500 MiB). At
   most one process per slot, `CUDA_VISIBLE_DEVICES=1` for both.
3. A crashed job is logged in `failed`, does not block an eligible arm; the
   queue writes `pipeline_status.json` and per-job `placement.json`.
4. Resume after an interruption with `pipeline.py --resume` (same runtime).

Schedule per dataset: SYSU then LEVIR; `FORECAST_HOURS` 3.2 h / 3.0 h per job.
`ALL` jobs at t=0, then the three ablation arms after both ALL complete.

## Fixed workflow

Local (only models/ and this Run1 directory are packaged; runtime is frozen):

```powershell
python train_scripts/CASA-CurvedTriOp/Run1/bootstrap.py
```

`bootstrap.py` writes `outputs/CASA-CurvedTriOp/Run1/{source_manifest.json,
runtime_manifest.json,runtime_bundle.tar.gz}` and uploads to
`/home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/Run1`. It refuses to overwrite
an existing remote `readiness.json`; frozen runtime must not be modified.

Server:

```bash
cd /home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/Run1/runtime/train_scripts/CASA-CurvedTriOp/Run1
source environment.sh
CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda --calibrate-device cuda
MINOR_GPUS=1 MINOR_SLOTS=2 python pipeline.py
```

`prepare.py` builds runtime, runs unit tests (`test_curved_tar.py`), checks
CLI/compile, validates the 8-job matrix, runs the curved calibration for both
datasets, smoke-tests all four arms, verifies deployment folding (ALL / NO_CURVED
/ NO_HRA / NO_BOTH) and writes `readiness.json` and `scheduling.json`. Only after
a passing readiness should `pipeline.py` start. Launch long runs with the
project's `outputs/remote_cmds/launch_remote.py` per `.codex/SERVER.md`; do not
use interactive SSH for training. `--skip-calibration` / `--skip-fold` exist
for debugging only and are recorded in readiness.

Check progress/status from your local tree:

```powershell
python outputs/remote_cmds/run.py ...  # for ad-hoc remote checks
```

After both ALL jobs finish, inspect `/home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/Run1/pipeline_status.json`.

## Results and contrasts

Train logs keep every step in `train_log.txt`; `compare.py` reads the **last**
complete `=== TEST RESULTS ===` block (after selection) and prints F1 per arm
and the pre-registered single-seed factorial contrasts:

- curved TAR with HRA: `ALL − NO_CURVED`
- HRA with curved TAR: `ALL − NO_HRA`
- curved TAR without HRA: `NO_HRA − NO_BOTH`
- HRA without curved TAR: `NO_CURVED − NO_BOTH`
- interaction: `(ALL − NO_CURVED) − (NO_HRA − NO_BOTH)`

Nominal gate: `minimum = 0.36 pp`; inside `|Δ| ≤ 0.32 pp` is "inside noise".
These thresholds are inherited from the Run7 SYSU noise scale, not measured on
this run; this is a single-seed exploratory ablation. A within-noise result is
not evidence of an effect; a multi-seed confirmation is required before
claiming a stable contrast.

Collect locally after jobs finish:

```powershell
python train_scripts/CASA-CurvedTriOp/Run1/collect_results.py
```

This downloads outputs/checkpoints via the project tools, updates
`docs/experiment_metrics.xlsx`, snapshots `models_and_metrics` TXT, and runs
`compare.py --root outputs/CASA-CurvedTriOp/Run1` to write
`comparison.{md,json}` and `models_and_metrics.txt`. Results are **not**
independent blind-test claims beyond val selection: record `selection_split=val`
and `test_primary_threshold=0.5` in the snapshot.

## Files

- `config.py` — arms, job order, reservations, contrasts, protocol.
- `validate.py` — matrix/CLI/model/fold/no-op/gradient checks.
- `prepare.py` — runtime + unit tests + calibration + smoke + fold on GPU 1.
- `environment_probe.py`, `environment.sh` — preflight environment.
- `bootstrap.py` — stage local models/ + Run1 runtime and fingerprint it.
- `run_one.py` — one arm/dataset training command and log redirection.
- `pipeline.py` — GPU-1 two-slot scheduler with the ALL-first barrier.
- `compare.py` — arm/contrast tables from last TEST blocks.
- `collect_results.py` — download + metrics workbook + TXT snapshot + compare.
- `benchmark.py` — deploy inference latency/params on one GPU.

## Status

- Code staged in working tree; server training not started yet (2026-12-17).
- No result here is a completed experiment; populate this README section after
  Run1 finishes with the TEST table, downloaded artifact paths, and whether the
  pre-registered contrasts passed.
