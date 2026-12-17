"""Configuration for CASA-DualStream / Run1.

Eight jobs = four clean ablation arms x two datasets (SYSU-CD-256, LEVIR-CD-256).
Protocol is fixed at casa_dualstream_run1_v1.  All paths can be overridden by
environment variables so the same scripts can be validated locally and staged on
the GPU server without editing source.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DUAL_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("DUAL_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "DUAL_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run1"))
PRETRAINED = Path(os.environ.get(
    "DUAL_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = Path(__file__).resolve().parent

PROTOCOL = "casa_dualstream_run1_v1"
SEED = 2334
SELECTION = "val"
GPUS = tuple(int(item) for item in os.environ.get("DUAL_GPUS", "1").split(","))
SLOTS = int(os.environ.get("DUAL_SLOTS", "2"))
HEADROOM = 1024

DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

# The four rows requested for the clean ablation table.
ARMS = {
    "FULL": dict(module="dualstream", decoder="dcr", reservation_mib=13000),
    "WO_DUALSTREAM": dict(module="encoder", decoder="dcr", reservation_mib=11000),
    "WO_DCR": dict(module="dualstream", decoder="plain", reservation_mib=11500),
    "BASE": dict(module="encoder", decoder="plain", reservation_mib=10000),
}
ARM_ORDER = ("FULL", "WO_DUALSTREAM", "WO_DCR", "BASE")
JOBS = tuple((arm, dataset) for dataset in DATASETS for arm in ARM_ORDER)

# Measured by the local test suite (see models/README.md).
TRAINABLE_PARAMS = {
    "FULL": 2004731,
    "WO_DUALSTREAM": 1953740,
    "WO_DCR": 1923184,
    "BASE": 1872193,
}
DEPLOY_PARAMS = {
    "FULL": 1967152,
    "WO_DUALSTREAM": 1916161,
    "WO_DCR": 1923184,
    "BASE": 1872193,
}
# Rough per-job wall-clock forecast from Run7 (only used for dry-run forecasts).
FORECAST_HOURS = {(arm, dataset): (2.8 if dataset.startswith("SYSU") else 2.5)
                  for arm, dataset in JOBS}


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
    spec = ARMS[arm]
    return ["--module", spec["module"], "--decoder", spec["decoder"]]
