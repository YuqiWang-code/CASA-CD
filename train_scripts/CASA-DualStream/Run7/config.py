"""Configuration for CASA-DualStream / Run7.

Eight jobs (seed 2334, val selection, test at fixed 0.5):
  SYSU:  B, B_R, E_R, H_R
  LEVIR: B, L, E, H
``*_R`` jobs run the same model arm with the training-only same-image
hard-grid ranking loss (--rank-weight 0.05).  Dataset recipes, 40k-step
budgets and parameter counts are defined by the Run7 plan and train_CASA.py.
Protocol ``casa_dualstream_run7_v1``.
"""
import os
from pathlib import Path

DEFAULT_ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7")
ROOT = Path(os.environ.get("DUAL_ROOT", str(DEFAULT_ROOT)))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("DUAL_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "DUAL_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run7"))
PRETRAINED = Path(os.environ.get(
    "DUAL_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = Path(__file__).resolve().parent

PROTOCOL = "casa_dualstream_run7_v1"
SEED = 2334
SELECTION = "val"
BASE_LR = 5e-4
RANK_WEIGHT = 0.05
EMA_DECAY = 0.997
EMA_START_STEP = 200
BATCH_SIZE = 32
NUM_WORKERS = 1
GPUS = tuple(int(item) for item in os.environ.get("DUAL_GPUS", "1").split(","))
SLOTS = int(os.environ.get("DUAL_SLOTS", "3"))
HEADROOM = 1024

DATASETS = ("LEVIR-CD-256", "SYSU-CD-256")
MAX_STEPS = {
    "LEVIR-CD-256": 40182,
    "SYSU-CD-256": 40125,
    "WHU-CD-256": 40145,
    "CDD-CD-256": 40248,
}
ENCODER_LR_MULT = {
    "LEVIR-CD-256": 1.0,
    "SYSU-CD-256": 0.25,
    "WHU-CD-256": 1.0,
    "CDD-CD-256": 0.25,
}
DEEP_SUPERVISION_WEIGHTS = {
    "LEVIR-CD-256": [1.5, 1.0, 1.0, 0.5],
    "SYSU-CD-256": [1.0, 1.0, 1.0, 1.0],
    "WHU-CD-256": [1.5, 1.0, 1.0, 0.5],
    "CDD-CD-256": [1.0, 1.0, 1.0, 1.0],
}
RANK_OBJECTIVE = "same_image_hard_grid_softplus"

# Job labels are (dataset, model-arm, ranking-loss) experiments.
ARMS = {
    "B": dict(model_arm="B", rank_weight=0.0, reservation_mib=10500),
    "B_R": dict(model_arm="B", rank_weight=RANK_WEIGHT, reservation_mib=10500),
    "L": dict(model_arm="L", rank_weight=0.0, reservation_mib=10500),
    "E": dict(model_arm="E", rank_weight=0.0, reservation_mib=11000),
    "E_R": dict(model_arm="E", rank_weight=RANK_WEIGHT, reservation_mib=11000),
    "H": dict(model_arm="H", rank_weight=0.0, reservation_mib=11000),
    "H_R": dict(model_arm="H", rank_weight=RANK_WEIGHT, reservation_mib=11000),
}
ARM_ORDER = ("B", "B_R", "L", "E", "E_R", "H", "H_R")
# Priority order per plan 6.1: SYSU B/B_R/E_R and LEVIR B/L first.
JOBS = (
    ("B", "SYSU-CD-256"),
    ("B_R", "SYSU-CD-256"),
    ("E_R", "SYSU-CD-256"),
    ("B", "LEVIR-CD-256"),
    ("L", "LEVIR-CD-256"),
    ("E", "LEVIR-CD-256"),
    ("H", "LEVIR-CD-256"),
    ("H_R", "SYSU-CD-256"),
)
PLAN_JOB_IDS = {
    ("B", "SYSU-CD-256"): "01",
    ("B_R", "SYSU-CD-256"): "02",
    ("E_R", "SYSU-CD-256"): "03",
    ("B", "LEVIR-CD-256"): "04",
    ("L", "LEVIR-CD-256"): "05",
    ("E", "LEVIR-CD-256"): "06",
    ("H", "LEVIR-CD-256"): "07",
    ("H_R", "SYSU-CD-256"): "08",
}
FORECAST_HOURS = {
    (job, dataset): (3.0 if dataset.startswith("SYSU") else 2.7)
    for job, dataset in JOBS
}
assert set(PLAN_JOB_IDS) == set(JOBS)
assert set(ARMS) == set(ARM_ORDER)

MODEL_TRAINABLE_PARAMS = {
    "B": 1988943,
    "L": 2052687,
    "E": 2058831,
    "H": 2058831,
}
MODEL_DEPLOY_PARAMS = {
    "B": 1951364,
    "L": 2015108,
    "E": 2021252,
    "H": 2021252,
}
TRAINABLE_PARAMS = {
    job: MODEL_TRAINABLE_PARAMS[ARMS[job]["model_arm"]] for job in ARMS}
DEPLOY_PARAMS = {
    job: MODEL_DEPLOY_PARAMS[ARMS[job]["model_arm"]] for job in ARMS}


def experiments():
    """Every (job_label, dataset) pair in scheduling priority order."""
    return list(JOBS)


def run_dir(job, dataset):
    return ROOT / job / dataset


def checkpoint_dir(job, dataset):
    return CHECKPOINTS / job / dataset


def train_script():
    return RUNTIME / "models" / "train_CASA.py"


def seed_for(job):
    return SEED


def rank_weight(job):
    return float(ARMS[job]["rank_weight"])


def model_arm(job):
    return ARMS[job]["model_arm"]


def reservation_mib(job):
    return ARMS[job]["reservation_mib"]


def model_options(job):
    return ["--arm", model_arm(job), "--rank-weight", f"{rank_weight(job):.2f}"]


def max_steps(dataset):
    return MAX_STEPS[dataset]
