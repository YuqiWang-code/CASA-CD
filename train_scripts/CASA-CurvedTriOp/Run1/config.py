"""CASA-CurvedTriOp / Run1: factorial ablation of the parallel curved TAR and HRA.

Two datasets (SYSU-CD-256, LEVIR-CD-256) x four arms (single seed 2334, same
schedule, only GPU 1, two slots):

ALL         manifold HRA (Lorentz prototype pooling) + TAR cg_curved_all + DCR
NO_CURVED   manifold HRA + TAR cg (no parallel CurvedTriOp) + DCR
NO_HRA      no retrieval module + TAR cg_curved_all + DCR
NO_BOTH     no retrieval module + TAR cg (neither curved TAR nor HRA) + DCR

The ALL arm for both datasets must complete before any of the other three arms
is dispatched (pipeline.py enforces the barrier).  Pre-registered contrasts are
declared in CONTRASTS below; they are single-seed ablation contrasts with a
nominal threshold inherited from the Run7 SYSU noise scale and are reported as
exploratory, not as independent-test confirmation.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get(
    "MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/Run1"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS",
    "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-CurvedTriOp/Run1"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_curved_triop_run1_v1"
GPUS = tuple(int(item) for item in os.environ.get("MINOR_GPUS", "1").split(","))
SLOTS = int(os.environ.get("MINOR_SLOTS", "2"))
HEADROOM = 1024
SEED = 2334
SELECTION = "val"
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")
CURVED_TARS = ("cg_curved", "cg_curved_all")

_COMMON = dict(decoder="reparam", seed=SEED, support="mass", detail=False,
               edge_weight=0.0, edge_detach="retrieval", edge_scales="all",
               aggregate="lorentz")

ARMS = {
    "ALL": dict(module="manifold", tar="cg_curved_all", prototype_pooling="lorentz",
                **_COMMON),
    "NO_CURVED": dict(module="manifold", tar="cg", prototype_pooling="lorentz",
                      **_COMMON),
    "NO_HRA": dict(module="none", tar="cg_curved_all", prototype_pooling="euclidean",
                   **_COMMON),
    "NO_BOTH": dict(module="none", tar="cg", prototype_pooling="euclidean",
                    **_COMMON),
}
ARM_ORDER = ("ALL", "NO_CURVED", "NO_HRA", "NO_BOTH")
FIRST_ARM = "ALL"

# Arm-major order: the two ALL jobs are first; pipeline.py additionally enforces
# the barrier that no non-ALL job starts until both ALL jobs are complete.
JOBS = tuple((arm, dataset) for arm in ARM_ORDER for dataset in DATASETS)

TRAINABLE_PARAMS = {"ALL": 2244530, "NO_CURVED": 2111283,
                    "NO_HRA": 2226708, "NO_BOTH": 2093461}
DEPLOY_PARAMS = {"ALL": 2194399, "NO_CURVED": 2061664,
                 "NO_HRA": 2176577, "NO_BOTH": 2043842}
# Two concurrent jobs must fit under 32607 - HEADROOM = 31583 MiB on GPU1.
# Measured on GPU1 (batch 32, 256x256, train, peak PyTorch reserved): ALL 15760,
# NO_CURVED 12198, NO_HRA 12870, NO_BOTH 9244 MiB (+ ~0.6 GiB CUDA context).
# ALL therefore cannot co-reside with another ALL; 17000 keeps the two ALL
# barrier jobs sequential, while the other six jobs still pair two-wide.
DEFAULT_RESERVATIONS = {"ALL": 17000, "NO_CURVED": 13500,
                        "NO_HRA": 14000, "NO_BOTH": 10500}
BENCH = {arm: arm for arm in ARM_ORDER}
EDGE_WEIGHT = 0.0
EDGE_DILATE = 1
REFERENCE = {}

# Single-seed factorial contrasts; positive = positive - negative (pp).
MIN_EFFECT_PP = 0.36
NOISE_PP = 0.32
CONTRASTS = {
    "curved_with_hra": dict(
        positive="ALL", negative="NO_CURVED", minimum=MIN_EFFECT_PP, noise=NOISE_PP,
        note="parallel curved TAR effect while HRA is on"),
    "hra_with_curved": dict(
        positive="ALL", negative="NO_HRA", minimum=MIN_EFFECT_PP, noise=NOISE_PP,
        note="HRA (manifold + Lorentz pooling) effect while curved TAR is on"),
    "curved_without_hra": dict(
        positive="NO_HRA", negative="NO_BOTH", minimum=MIN_EFFECT_PP, noise=NOISE_PP,
        note="parallel curved TAR effect without HRA"),
    "hra_without_curved": dict(
        positive="NO_CURVED", negative="NO_BOTH", minimum=MIN_EFFECT_PP, noise=NOISE_PP,
        note="HRA effect without parallel curved TAR"),
    "curved_x_hra_interaction": dict(
        kind="interaction", cells=("ALL", "NO_CURVED", "NO_HRA", "NO_BOTH"),
        minimum=MIN_EFFECT_PP, noise=NOISE_PP,
        note="(ALL - NO_CURVED) - (NO_HRA - NO_BOTH)"),
}


def experiments():
    """Every (arm, dataset) pair in scheduling order (ALL first)."""
    return list(JOBS)


def run_dir(arm, dataset):
    return ROOT / arm / dataset


def checkpoint_dir(arm, dataset):
    return CHECKPOINTS / arm / dataset


def scale_file(dataset):
    """Per-dataset initial-curvature calibration JSON (train split only)."""
    return ROOT / "scales" / f"{dataset}.json"


def uses_curvature(arm):
    return ARMS[arm]["tar"] in CURVED_TARS


def train_script():
    return RUNTIME / "models" / "train_CASA.py"


def model_options(arm, dataset=None):
    spec = ARMS[arm]
    options = ["--module", spec["module"], "--context-heads", "1",
               "--tar-variant", spec["tar"], "--decoder-variant", spec["decoder"],
               "--support", spec["support"], "--selection-split", SELECTION,
               "--head", "euc"]
    if spec["edge_weight"] > 0:
        options += ["--edge-weight", str(spec["edge_weight"]),
                    "--edge-dilate", str(EDGE_DILATE),
                    "--edge-detach", spec["edge_detach"],
                    "--edge-scales", spec["edge_scales"]]
    if spec["module"] == "manifold":
        options += ["--aggregate", spec["aggregate"],
                    "--prototype-pooling", spec["prototype_pooling"]]
    if uses_curvature(arm):
        options += ["--curvature", "learn", "--curv-attn", "uniform",
                    "--curv-h-mode", "cyclic", "--curv-branches", "TSH"]
        if dataset is not None:
            options += ["--curv-calibration", str(scale_file(dataset))]
    return options


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_for(arm):
    return DEFAULT_RESERVATIONS[arm]


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[arm]


FORECAST_HOURS = {
    (arm, dataset): (3.2 if dataset.startswith("SYSU") else 3.0)
    for arm, dataset in JOBS
}
