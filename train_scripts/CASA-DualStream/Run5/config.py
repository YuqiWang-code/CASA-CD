"""Configuration for CASA-DualStream / Run5.

Eight jobs = four clean ablation arms x two datasets (LEVIR-CD-256, SYSU-CD-256).
All arms keep MCCD-GP and DCR; the attention path is either off (WO_ATTN),
Run4 supervised paired attention (R4_SUP), tied-radius joint attention (TIED),
or free-radius joint attention (ALL). Protocol ``casa_dualstream_run5_v1``.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DUAL_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("DUAL_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "DUAL_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run5"))
PRETRAINED = Path(os.environ.get(
    "DUAL_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = Path(__file__).resolve().parent

PROTOCOL = "casa_dualstream_run5_v1"
SEED = 2334
SELECTION = "val"
GUIDE_WEIGHT = 0.1
GPUS = tuple(int(item) for item in os.environ.get("DUAL_GPUS", "1").split(","))
SLOTS = int(os.environ.get("DUAL_SLOTS", "3"))
HEADROOM = 1024

DATASETS = ("LEVIR-CD-256", "SYSU-CD-256")

# ALL first for scheduling; WO_ATTN is the reduced direct-injection comparator.
ARMS = {
    "WO_ATTN": dict(dualstream=True, mccd=True, attention=False, joint=False,
                    attention_mode="none",
                    tied=False, reservation_mib=10000),
    "R4_SUP": dict(dualstream=True, mccd=True, attention=True, joint=False,
                   attention_mode="paired",
                   tied=False, reservation_mib=10500),
    "TIED": dict(dualstream=True, mccd=True, attention=True, joint=True,
                 attention_mode="joint_tied",
                 tied=True, reservation_mib=10500),
    "ALL": dict(dualstream=True, mccd=True, attention=True, joint=True,
                attention_mode="joint_free",
                tied=False, reservation_mib=10500),
}
ARM_ORDER = ("WO_ATTN", "R4_SUP", "TIED", "ALL")
JOBS = tuple((arm, dataset) for arm in ("ALL", "R4_SUP", "TIED", "WO_ATTN")
             for dataset in DATASETS)
# Plan §6 numbers the same eight runs in a different presentation order.
PLAN_JOB_IDS = {
    ("WO_ATTN", "SYSU-CD-256"): "01",
    ("R4_SUP", "SYSU-CD-256"): "02",
    ("TIED", "SYSU-CD-256"): "03",
    ("ALL", "SYSU-CD-256"): "04",
    ("WO_ATTN", "LEVIR-CD-256"): "05",
    ("R4_SUP", "LEVIR-CD-256"): "06",
    ("TIED", "LEVIR-CD-256"): "07",
    ("ALL", "LEVIR-CD-256"): "08",
}
assert set(PLAN_JOB_IDS) == set(JOBS)

# Measured by the local test/validate suite.
TRAINABLE_PARAMS = {
    "WO_ATTN": 1988943,
    "R4_SUP": 1993124,
    "TIED": 1993144,
    "ALL": 1993112,
}
DEPLOY_PARAMS = {
    "WO_ATTN": 1951364,
    "R4_SUP": 1955480,
    "TIED": 1955500,
    "ALL": 1955468,
}
FORECAST_HOURS = {
    (arm, dataset): (3.0 if dataset.startswith("SYSU") else 2.7)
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
