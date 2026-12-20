"""Configuration for CASA-DualStream / Run3.

Eight jobs = four clean ablation arms x two datasets (LEVIR-CD-256, SYSU-CD-256),
ordered with the complete ALL arm first.  Protocol is fixed at
``casa_dualstream_run3_v1``.  Paths can be overridden by environment variables
so the same scripts can be validated locally and staged on the GPU server
without editing source.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DUAL_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("DUAL_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "DUAL_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run3"))
PRETRAINED = Path(os.environ.get(
    "DUAL_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = Path(__file__).resolve().parent

PROTOCOL = "casa_dualstream_run3_v1"
SEED = 2334
SELECTION = "val"
EVIDENCE_WEIGHT = 0.1
GPUS = tuple(int(item) for item in os.environ.get("DUAL_GPUS", "1").split(","))
SLOTS = int(os.environ.get("DUAL_SLOTS", "3"))
HEADROOM = 1024

DATASETS = ("LEVIR-CD-256", "SYSU-CD-256")

# ALL is first and is the largest arm; WO_MCCD has the same parameter count
# because plain and grouped MCCD decomposition both use 62,851 parameters.
# Reservations are sized from the measured Run2 peaks on GPU1
# (ALL 8252, WO_ATTN 7817, WO_MCCD 8204, BASE 7548 MiB), leaving >2 GiB
# per job above the observed peak.  Three slots use at most 31500 MiB
# reserved, which fits the 32607-1024=31583 MiB GPU1 budget.
ARMS = {
    "ALL": dict(dualstream=True, mccd=True, attention=True, reservation_mib=10500),
    "WO_ATTN": dict(dualstream=True, mccd=True, attention=False, reservation_mib=10000),
    "WO_MCCD": dict(dualstream=True, mccd=False, attention=True, reservation_mib=10500),
    "BASE": dict(dualstream=False, mccd=False, attention=False, reservation_mib=9500),
}
ARM_ORDER = ("ALL", "WO_ATTN", "WO_MCCD", "BASE")
# Arm-major order: both ALL jobs are offered before any reduced arm.
JOBS = tuple((arm, dataset) for arm in ARM_ORDER for dataset in DATASETS)

# Measured by the local test suite (see models/README.md).
TRAINABLE_PARAMS = {
    "ALL": 1993124,
    "WO_ATTN": 1988943,
    "WO_MCCD": 1993124,
    "BASE": 1953740,
}
DEPLOY_PARAMS = {
    "ALL": 1955480,
    "WO_ATTN": 1951364,
    "WO_MCCD": 1955480,
    "BASE": 1916161,
}
# Rough per-job wall-clock forecast (only used for dry-run forecasts).
FORECAST_HOURS = {
    (arm, dataset): (2.8 if dataset.startswith("SYSU") else 2.5)
    for arm, dataset in JOBS
}


def experiments():
    """Every (arm, dataset) pair in scheduling order."""
    return list(JOBS)


def run_dir(arm, dataset):
    return ROOT / arm / dataset


def checkpoint_dir(arm, dataset):
    return CHECKPOINTS / arm / dataset


def train_script():
    return RUNTIME / "models" / "train_CASA.py"


def seed_for(arm):
    return SEED


def reservation_mib(arm):
    return ARMS[arm]["reservation_mib"]


def model_options(arm):
    return ["--arm", arm]
