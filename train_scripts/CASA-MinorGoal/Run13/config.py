"""Run13: HRA-LSD, a semantic-conditioned local spatial decomposition.

Run11 showed that global prototype retrieval gave no repeatable accuracy gain.
Run12 showed that a direct high-resolution centre difference written onto the
128x128 logits hurt, and that eight-neighbour relations repaired the damage.
The review of Run12R asked for a different question: split the two-date
comparison into a *regional* change and a *local detail* component in a common
tangent space, keep every spatial position, and let the finest fused semantic
map (DCR ``d1``) decide how much of it to accept inside the FineRefine hidden
features.  The hyperbolic version is compared with a strictly matched Euclidean
one; a tie ends the hyperbolic accuracy line.

Arms (Run10/11 cg trunk, two seeds, SYSU then LEVIR):

    CTRL    single-LN difference guide only (identity feature path)
    E_LOW   Euclidean low-pass change, local detail column block zeroed
    E_FULL  Euclidean low-pass + local detail
    H_FULL  Lorentz centroid / shared Log + parallel transport, low-pass + detail

All four arms share one ``DiffGuide`` so the guide objective has one graph.
No CTRL is reused from Run12/Run12R: those runs used different code trees and
different protocols, and the fairness of the matrix depends on every arm being
initialised by the same constructor in the same order.  The round therefore runs
all 16 jobs.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get("MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED", "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_minor_run13_lsd_v1"
# this round is authorized on physical GPU 0 only
GPUS = tuple(int(item) for item in os.environ.get("MINOR_GPUS", "0").split(","))
SLOTS = int(os.environ.get("MINOR_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32
LSD_DIM = 16

# SYSU first, then LEVIR.
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

BASE_ARMS = {
    "CTRL": dict(module="guide", tar="cg", lsd_geometry=None, lsd_detail=None),
    "E_LOW": dict(module="lsd", tar="cg", lsd_geometry="euclidean", lsd_detail=False),
    "E_FULL": dict(module="lsd", tar="cg", lsd_geometry="euclidean", lsd_detail=True),
    "H_FULL": dict(module="lsd", tar="cg", lsd_geometry="lorentz", lsd_detail=True),
}
BASE_ORDER = ("CTRL", "E_LOW", "E_FULL", "H_FULL")


def arm_name(base, seed):
    return f"{base}-{seed}"


def base_of(arm):
    return arm.rsplit("-", 1)[0]


def seed_of(arm):
    return int(arm.rsplit("-", 1)[1])


ARMS = {arm_name(base, seed): dict(BASE_ARMS[base], seed=seed)
        for base in BASE_ORDER for seed in SEEDS}
ARM_ORDER = tuple(sorted(ARMS, key=lambda name: (BASE_ORDER.index(base_of(name)), seed_of(name))))

JOBS = tuple((arm, dataset) for dataset in DATASETS for arm in ARM_ORDER)

# Measured by the local CPU audit (validate.py) and re-checked by prepare.py.
# The LSD arms add exactly 3200 parameters: LayerNorm(16) 32, 16->8 projection
# 128, 16->16 mixer 256, DW3x3 144, 64->16 semantic projection 1024, 32->16 gate
# 528, 16->64 output 1024, gamma 64.  CTRL keeps the Run12 budget.
_TRAINABLE = {"CTRL": 2072276, "E_LOW": 2075860, "E_FULL": 2075860, "H_FULL": 2075860}
_DEPLOY = {"CTRL": 2025667, "E_LOW": 2029251, "E_FULL": 2029251, "H_FULL": 2029251}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# The evidence is 128x128x16 and the mixer is depthwise at that resolution; the
# Run12R measurements put the 128x128 arms just above 10.6 GiB.  A larger
# reservation leaves room for the Lorentz closed forms without changing batch
# size or the slot count.
DEFAULT_RESERVATIONS = {arm: (10000 if base_of(arm) == "CTRL" else 11200) for arm in ARMS}
BENCH = {arm: base_of(arm) for arm in ARMS}

# Pre-registered val gates.  ``minimum`` is the effect that counts as real.
# 0.39 pp is the Run11 trunk noise sigma, 0.59 pp is max(0.36, 1.5 sigma) for a
# module-level change, and 0.36 pp is one noise unit for a single-axis contrast.
GATES = {
    "E_LOW": dict(versus="CTRL", minimum=0.59, noise=0.39,
                  note="does the local low-pass change alone help the finest head?"),
    "E_FULL": dict(versus="E_LOW", minimum=0.36, noise=0.39,
                   note="single axis: the local detail block"),
    "H_FULL": dict(versus="E_FULL", minimum=0.36, noise=0.39,
                   note="single axis: Lorentz centroid/Log/transport vs Euclidean"),
}
# Every candidate also has to clear the module-level gate against CTRL, and no
# arm may lose more than 0.36 pp on the other dataset.
FINAL_GATE = dict(versus="CTRL", minimum=0.59, other_dataset_floor=-0.36, noise=0.39)
# The geometry axis is judged on the primary library (both seeds positive) and
# the other library must not drop by more than one noise unit.
GEOMETRY_GATE = dict(candidate="H_FULL", versus="E_FULL", minimum=0.36,
                     primary=DATASETS[0], other=DATASETS[1],
                     other_dataset_floor=-0.36, noise=0.39)
PRIMARY_CONTRAST = ("H_FULL", "E_FULL")
# Small-object protection gate on validation: a candidate must not trade F1 for a
# loss of tiny-object recall.  Deltas are candidate minus CTRL, in percentage
# points of the metric; ``recall_floor`` applies to both component and pixel
# recall of the 1-16 px stratum, ``background_fp_ceiling`` caps the increase of
# the background false-positive rate.  The gate has to hold on both libraries.
SMALL_OBJECT_GATE = dict(stratum="1-16", coverage=0.5,
                         recall_floor=-1.0, background_fp_ceiling=0.05,
                         note="no F1/recall trade-off on tiny objects")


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
                   decoder_variant="reparam", lsd_dim=LSD_DIM)
    if spec["module"] == "lsd":
        options.update(lsd_geometry=spec["lsd_geometry"], lsd_detail=spec["lsd_detail"])
    return options


def model_options(arm):
    spec = ARMS[arm]
    options = ["--module", spec["module"],
               "--tar-variant", spec["tar"], "--decoder-variant", "reparam",
               "--selection-split", SELECTION,
               "--ds-weights", "1,0.5,0.25,0.125"]
    if spec["module"] == "lsd":
        options += ["--lsd-geometry", spec["lsd_geometry"], "--lsd-dim", str(LSD_DIM)]
        if not spec["lsd_detail"]:
            options += ["--no-lsd-detail"]
    return options


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_for(arm):
    return DEFAULT_RESERVATIONS[arm]


FORECAST_HOURS = {(arm, dataset): (3.2 if dataset.startswith("SYSU") else 3.4)
                  for arm, dataset in JOBS}


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[arm]


def steps_for(arm):
    return MAX_STEPS


def batch_for(arm):
    return BATCH_SIZE


def pretrained_for(arm):
    return PRETRAINED
