"""Configuration for CASA-DualStream / Run6.

Ten jobs = five arms x two datasets (LEVIR-CD-256, SYSU-CD-256).
All arms keep MCCD-GP and DCR; attention is off for ``WO_ATTN`` and GHPA-R6
for the other four arms:
  R6_QNORM : unit queries with bounded learned radii
  R6_MATCH : R6_QNORM + per-scale inverse temperature and bias
  R6_SCALE : R6_MATCH + per-scale evidence weights
  ALL      : R6_SCALE parameters + training-only evidence BCE weight 0.1
Protocol ``casa_dualstream_run6_v1``.
"""
import os
from pathlib import Path

DEFAULT_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6")
ROOT = Path(os.environ.get("DUAL_ROOT", str(DEFAULT_ROOT)))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("DUAL_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "DUAL_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run6"))
PRETRAINED = Path(os.environ.get(
    "DUAL_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = Path(__file__).resolve().parent

PROTOCOL = "casa_dualstream_run6_v1"
SEED = 2334
SELECTION = "val"
TRAIN_STEPS = 40000
GUIDE_WEIGHT = 0.1
EVIDENCE_WEIGHT = 0.1
GPUS = tuple(int(item) for item in os.environ.get("DUAL_GPUS", "1").split(","))
SLOTS = int(os.environ.get("DUAL_SLOTS", "3"))
HEADROOM = 1024

DATASETS = ("LEVIR-CD-256", "SYSU-CD-256")

# Canonical arm order matches models/casa_net.py.
ARMS = {
    "WO_ATTN": dict(dualstream=True, mccd=True, attention=False, joint=False,
                    attention_mode="none", tied=False, reservation_mib=10000),
    "R6_QNORM": dict(dualstream=True, mccd=True, attention=True, joint=True,
                     attention_mode="joint_qnorm", tied=False,
                     reservation_mib=10500),
    "R6_MATCH": dict(dualstream=True, mccd=True, attention=True, joint=True,
                     attention_mode="joint_match", tied=False,
                     reservation_mib=10500),
    "R6_SCALE": dict(dualstream=True, mccd=True, attention=True, joint=True,
                     attention_mode="joint_scale", tied=False,
                     reservation_mib=10500),
    "ALL": dict(dualstream=True, mccd=True, attention=True, joint=True,
                attention_mode="joint_all", tied=False, reservation_mib=10500),
}
ARM_ORDER = ("WO_ATTN", "R6_QNORM", "R6_MATCH", "R6_SCALE", "ALL")
JOBS = tuple((arm, dataset)
             for arm in ("ALL", "R6_SCALE", "R6_MATCH", "R6_QNORM", "WO_ATTN")
             for dataset in DATASETS)
PLAN_JOB_IDS = {
    **{("WO_ATTN", "LEVIR-CD-256"): "01",
       ("R6_QNORM", "LEVIR-CD-256"): "02",
       ("R6_MATCH", "LEVIR-CD-256"): "03",
       ("R6_SCALE", "LEVIR-CD-256"): "04",
       ("ALL", "LEVIR-CD-256"): "05"},
    **{("WO_ATTN", "SYSU-CD-256"): "06",
       ("R6_QNORM", "SYSU-CD-256"): "07",
       ("R6_MATCH", "SYSU-CD-256"): "08",
       ("R6_SCALE", "SYSU-CD-256"): "09",
       ("ALL", "SYSU-CD-256"): "10"},
}
assert set(PLAN_JOB_IDS) == set(JOBS)

TRAINABLE_PARAMS = {
    "WO_ATTN": 1988943,
    "R6_QNORM": 1993112,
    "R6_MATCH": 1993120,
    "R6_SCALE": 1993124,
    "ALL": 1993124,
}
DEPLOY_PARAMS = {
    "WO_ATTN": 1951364,
    "R6_QNORM": 1955468,
    "R6_MATCH": 1955476,
    "R6_SCALE": 1955480,
    "ALL": 1955480,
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


def evidence_weight(arm):
    return EVIDENCE_WEIGHT if arm == "ALL" else 0.0


def model_options(arm):
    return ["--arm", arm, "--evidence-weight", str(evidence_weight(arm))]
