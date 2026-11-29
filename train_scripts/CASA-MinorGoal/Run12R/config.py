"""Run12R: high-resolution local relational change on the encoder stem.

Run11 showed that a global prototype retrieval module gave no repeatable accuracy
gain.  Run12 moved the evidence before the TAR fusion (``s0``, 24ch, 64x64) and
wrote it back into the DCR ``d1``.  Run12 was stopped after two CTRL runs; the
review asked for three fixes at once:

* the operator moves one level finer: the evidence is the raw encoder **stem**
  (16ch, 128x128), i.e. before any fusion or down-sampling of the change signal;
* the write-back is applied to the 128x128 main logits produced by
  ``FineRefine``, never down-sampled again;
* the centre displacement is a true hyperbolic displacement (midpoint Log plus
  parallel transport to the origin) and eight neighbours (axis + diagonal)
  contribute geodesic relation differences.

For every position the evidence is a fixed 25-channel field

    R = [ |v| (16ch), log1p(d^2) (1ch), eight neighbour-relation differences (8ch) ]

followed by ``1x1(25->16) -> SiLU -> DW3x3 -> SiLU -> gamma -> 1x1(16->1)``.
``gamma`` is zero and the rest is regular initialised, so the arm is an exact
identity at step 0 but not a dead branch.  There are no prototypes, no global
QK, no support prior and no temperature.

Arms (Run10/11 cg trunk, two seeds, SYSU then LEVIR):

    CTRL    single-LN difference guide only (identity main path)
    POINT   centre evidence only, Euclidean, the eight relation columns are zero
    E_REL   centre + eight relations, Euclidean
    H_REL   centre + eight relations, Lorentz (midpoint Log + parallel transport)

The four arms share one ``DiffGuide`` so the guide objective has one
computation graph.  SYSU CTRL already exists from Run12 (same model code, same
trunk, same protocol); LEVIR CTRL was never trained and is included here.  Both
CTRL arms are still verified for graph equivalence by ``prepare.py``.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get("MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12R"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED", "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_minor_run12r_highres_rel_v1"
# this round is authorized on physical GPU 0 only
GPUS = tuple(int(item) for item in os.environ.get("MINOR_GPUS", "0").split(","))
SLOTS = int(os.environ.get("MINOR_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32

# SYSU first, then LEVIR.
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

BASE_ARMS = {
    "CTRL": dict(module="guide", tar="cg"),
    "POINT": dict(module="rel", tar="cg", rel_center_only=True, rel_geometry="euclidean"),
    "E_REL": dict(module="rel", tar="cg", rel_center_only=False, rel_geometry="euclidean"),
    "H_REL": dict(module="rel", tar="cg", rel_center_only=False, rel_geometry="lorentz"),
}
BASE_ORDER = ("CTRL", "POINT", "E_REL", "H_REL")


def arm_name(base, seed):
    return f"{base}-{seed}"


def base_of(arm):
    return arm.rsplit("-", 1)[0]


def seed_of(arm):
    return int(arm.rsplit("-", 1)[1])


ARMS = {arm_name(base, seed): dict(BASE_ARMS[base], seed=seed,
                                   detail=False, edge_weight=0.0,
                                   edge_detach="retrieval", edge_scales="all")
        for base in BASE_ORDER for seed in SEEDS}
ARM_ORDER = tuple(sorted(ARMS, key=lambda name: (BASE_ORDER.index(base_of(name)), seed_of(name))))

# The SYSU CTRL pair was completed in Run12 with this exact model code; only the
# LEVIR CTRL pair has to be trained here.  ``REFERENCE`` documents the read-only
# reuse and is never treated as a fresh Run12R run.
REFERENCE = {("CTRL-2334", "SYSU-CD-256"): dict(
        source="Run12", test_f1=82.3457, best_epoch=22,
        note="same CASANet graph, same cg trunk, same protocol; verified by prepare.py"),
    ("CTRL-2335", "SYSU-CD-256"): dict(
        source="Run12", test_f1=82.8560, best_epoch=34,
        note="same CASANet graph, same cg trunk, same protocol; verified by prepare.py")}
SKIP_JOBS = frozenset(REFERENCE)

JOBS = tuple((arm, dataset) for dataset in DATASETS for arm in ARM_ORDER
             if (arm, dataset) not in SKIP_JOBS)

# Measured by the local CPU audit (validate.py) and re-checked by prepare.py.
# The relational arms add exactly 864 parameters: LayerNorm(16) = 32,
# 16->16 projection = 256, 25->16 mixer = 400, DW3x3(16) = 144, gamma = 16,
# 16->1 output = 16.  CTRL keeps the Run12 budget (2072276 / 2025667).
_TRAINABLE = {"CTRL": 2072276, "POINT": 2073140, "E_REL": 2073140, "H_REL": 2073140}
_DEPLOY = {"CTRL": 2025667, "POINT": 2026531, "E_REL": 2026531, "H_REL": 2026531}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# The evidence is 128x128x25 and the mixer is depthwise at that resolution, so
# the relational arms are a little heavier than CTRL but still near 10 GiB.
DEFAULT_RESERVATIONS = {arm: (10000 if base_of(arm) == "CTRL" else 10600) for arm in ARMS}
BENCH = {arm: base_of(arm) for arm in ARMS}
EDGE_WEIGHT = 0.0
EDGE_DILATE = 1

# Pre-registered val gates.  ``minimum`` is the effect that counts as real and a
# negative minimum means "must not lose more than this".  0.39 pp is the Run11
# trunk noise sigma, 0.59 pp is max(0.36, 1.5 sigma) for a module-level change,
# and 0.36 pp is one noise unit for a single-axis comparison.
GATES = {
    "POINT": dict(versus="CTRL", minimum=0.59, noise=0.39,
                  note="a direct high-resolution two-date detail path"),
    "E_REL": dict(versus="POINT", minimum=0.36, noise=0.39,
                  note="single axis: eight neighbour relations, Euclidean"),
    "H_REL": dict(versus="E_REL", minimum=0.36, noise=0.39,
                  note="single axis: Lorentz midpoint displacement vs Euclidean"),
}

# The attribution question of the round is H_REL vs E_REL; a stable tie selects
# the Euclidean arm and ends the hyperbolic accuracy line.
PRIMARY_CONTRAST = ("H_REL", "E_REL")


def experiments():
    """Every (arm, dataset) pair in scheduling order."""
    return list(JOBS)


def run_dir(arm, dataset):
    return ROOT / arm / dataset


def checkpoint_dir(arm, dataset):
    return CHECKPOINTS / arm / dataset


def train_script():
    return RUNTIME / "models" / "train_CASA.py"


def context_kwargs(arm):
    """Constructor options for CASANet, shared by prepare/validate/benchmark."""
    spec = ARMS[arm]
    options = dict(module=spec["module"], tar_variant=spec["tar"],
                   decoder_variant="reparam", detail_head=spec["detail"],
                   edge_supervision=spec["edge_weight"] > 0,
                   edge_detach=spec["edge_detach"])
    if spec["module"] == "rel":
        options.update(rel_geometry=spec["rel_geometry"],
                       rel_relations=not spec["rel_center_only"])
    elif spec["module"] == "guide":
        options.update(guide_source="tar")
    return options


def model_options(arm):
    spec = ARMS[arm]
    options = ["--module", spec["module"], "--context-heads", "1",
               "--tar-variant", spec["tar"], "--decoder-variant", "reparam",
               "--selection-split", SELECTION,
               "--ds-weights", "1,0.5,0.25,0.125"]
    if spec["module"] == "rel":
        options += ["--rel-geometry", spec["rel_geometry"]]
        if spec["rel_center_only"]:
            options += ["--rel-center-only"]
    return options


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_for(arm):
    return DEFAULT_RESERVATIONS[arm]


FORECAST_HOURS = {(arm, dataset): (2.4 if dataset.startswith("SYSU") else 3.3)
                  for arm, dataset in JOBS}


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[arm]


def steps_for(arm):
    return MAX_STEPS


def batch_for(arm):
    return BATCH_SIZE


def pretrained_for(arm):
    return PRETRAINED
