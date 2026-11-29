"""Run12: the HRA moves from fused global prototypes to local relational change.

Run11 trained six arms with three independently switchable geometry axes on top
of the Run10 global prototype retrieval.  The result was a tie: no axis produced a
repeatable accuracy gain, the 32-token budget matched 224 within 0.14 pp, and the
module was pure overhead (2.09 vs 2.07 M parameters).  The Run11 review therefore
moved the representation *before* fusion: compare the two dates where they are,
on the native 64x64 ``s0`` features, and write the evidence back into the DCR's
finest level.

The module is ``model.layers.relational_change``.  For every position it builds a
21-channel evidence field

    R = [ |zA - zB| (16ch), log1p(d^2(zA,zB)) (1ch), four neighbour-relation
          differences |log1p(d^2(zA, zA_neighbour)) - log1p(d^2(zB, zB_neighbour))| ]

and adds ``gamma * W_o R`` to the DCR ``d1`` (64x64, 64ch) before the head and
``FineRefine``.  ``gamma`` is zero, ``W_o`` is not, so the arm starts as an exact
identity but is not dead.

Arms (all on the Run10/11 cg trunk, two seeds, SYSU then LEVIR):

    CTRL    single-LN difference guide only (identity main path)
    POINT   centre evidence only, Euclidean, four relation columns zero
    E_REL   centre + four relations, Euclidean, write-back to d1
    H_REL   centre + four relations, Lorentz, write-back to d1

The four arms share one ``DiffGuide`` (one 64ch LayerNorm + one 1x1 convolution)
so the guide objective is the same computational graph everywhere.  CTRL is not
Run11's control (that one normalised the difference stream twice); Run12's control
is retrained from the same ImageNet initialisation as the others.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get("MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED", "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_minor_run12_relational_v1"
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
    # identity main path; only the shared single-LN guide from the difference stream
    "CTRL": dict(module="guide", tar="cg"),
    # centre absolute displacement + centre distance; the four relation columns are
    # exact zeros, so this isolates "a direct two-date detail path" from relations
    "POINT": dict(module="rel", tar="cg", rel_center_only=True, rel_geometry="euclidean"),
    # centre + four neighbour relations, Euclidean
    "E_REL": dict(module="rel", tar="cg", rel_center_only=False, rel_geometry="euclidean"),
    # identical mechanism, Lorentz distance for centre and relations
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

JOBS = tuple((arm, dataset) for dataset in DATASETS for arm in ARM_ORDER)

# Measured by the local CPU audit (validate.py) and re-checked by prepare.py.
# The relational arms add exactly 1840 parameters (LayerNorm 24 = 48, 24->16
# projection = 384, 21->64 write-back = 1344, gamma = 64).
_TRAINABLE = {"CTRL": 2072276, "POINT": 2074116, "E_REL": 2074116, "H_REL": 2074116}
_DEPLOY = {"CTRL": 2025667, "POINT": 2027507, "E_REL": 2027507, "H_REL": 2027507}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# The relational evidence is 64x64x21 and the write-back is one 1x1 convolution,
# so the peak stays near the Run10 D_* range (~9.8 GiB) plus a small margin.
DEFAULT_RESERVATIONS = {arm: (9800 if base_of(arm) == "CTRL" else 10400) for arm in ARMS}
BENCH = {arm: base_of(arm) for arm in ARMS}
EDGE_WEIGHT = 0.0
EDGE_DILATE = 1
REFERENCE = {}

# Paired, one factor at a time.  ``minimum`` is the effect that counts as real;
# a negative minimum means "must not lose more than this".  Values are the Run11
# trunk noise sigma = 0.39 pp and the max(0.36, 1.5 sigma) = 0.59 pp gate.
GATES = {
    "POINT": dict(versus="CTRL", minimum=0.59, noise=0.39,
                  note="a direct two-date detail path before any relation term"),
    "E_REL": dict(versus="POINT", minimum=0.36, noise=0.39,
                  note="single axis: the four neighbour relations, Euclidean"),
    "H_REL": dict(versus="E_REL", minimum=0.36, noise=0.39,
                  note="single axis: Lorentz vs Euclidean local relation distance"),
}

# The attribution question of the round is H_REL vs E_REL; it is a gate, but a
# stable tie selects the Euclidean arm and ends the hyperbolic accuracy line.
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
