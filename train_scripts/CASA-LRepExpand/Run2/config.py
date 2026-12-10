"""Run2 (CASA-LRepExpand): hyperbolic multi-branch re-parameterization ablation.

The LRepOpt line (Run1) flattened the re-parameterization into a single
convolution plus a constant gradient multiplicity, so the training graph
carried no extra capacity.  LRepExpand goes the opposite way: every foldable
block trains as a multi-branch hyperbolic re-parameterization

    y = sinhc(s*|v|) * s * v        (spatial part of the Lorentz exponential)

whose branches are chosen so that the deployed graph is *exactly* one
convolution followed by the same anchor (BN folded, kernels embedded).  The
training graph therefore carries the knowledge-extraction branches (edge
1x3/3x1, dense/low-rank pointwise, signed difference, multi-scale depthwise)
while the deploy graph is a single layer per block.

Arms (manifold/cg trunk, two seeds, SYSU then LEVIR):

    REPARAM          Euclidean multi-branch re-parameterization (RepVGG family)
    LREPEXPAND       hyperbolic multi-branch LRepExpand blocks
    LREPEXPAND_HRA   LRepExpand + the HRA optimisation (--hra-opt)

Every arm shares the ManifoldContext construction order, so the matrix is a
structural comparison on top of the same trunk.  The train/deploy parameter
counts of the re-parameterized modules (2.09-3.31x) are audited per block by
``test_lrepopt.py``; the network-level trainable/deploy counts are listed below
and re-checked by ``prepare.py``.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get("MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-LRepExpand/Run2"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-LRepExpand/Run2"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED", "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_lrepexpand_run2_v1"
# physical GPU 0 (GPU 1 was busy with other users' jobs at submission time)
GPUS = tuple(int(item) for item in os.environ.get("MINOR_GPUS", "0").split(","))
SLOTS = int(os.environ.get("MINOR_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32

# SYSU first, then LEVIR (project convention).
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

BASE_ARMS = {
    "REPARAM": dict(module="manifold", tar="cg", reparam_mode="reparam", hra_opt=False),
    "LREPEXPAND": dict(module="manifold", tar="cg", reparam_mode="lrep_expand", hra_opt=False),
    "LREPEXPAND_HRA": dict(module="manifold", tar="cg", reparam_mode="lrep_expand", hra_opt=True),
}
BASE_ORDER = ("REPARAM", "LREPEXPAND", "LREPEXPAND_HRA")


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

# Audited locally on CPU (validate.py) and re-checked on the server (prepare.py):
# the four re-parameterized module families expand 2.09-3.31x during training
# and fold to a single convolution each at deploy; the deployed networks carry
# 19 anchor scalars more than REPARAM (one per LRepExpand block).
_TRAINABLE = {"REPARAM": 2111283, "LREPEXPAND": 2162198, "LREPEXPAND_HRA": 2164311}
_DEPLOY = {"REPARAM": 2061664, "LREPEXPAND": 2061683, "LREPEXPAND_HRA": 2063796}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
DEFAULT_RESERVATIONS = {arm: 12000 for arm in ARMS}

# Pre-registered val gates.  0.39 pp is the Run11 trunk noise sigma.
# Accuracy: LREPEXPAND must not lose more than one noise unit vs REPARAM on
# either library; a mean gain of at least one noise unit on both datasets with
# both seeds positive is reported as an improvement.  The expansion cost is
# reported as the trainable/deploy ratio of the re-parameterized module set.
ACCURACY_GATE = dict(candidate="LREPEXPAND", versus="REPARAM", floor=-0.39, improvement=0.39,
                     noise=0.39,
                     note="non-inferiority on both datasets, seed-paired on val")
EFFICIENCY_GATE = dict(candidate="LREPEXPAND", versus="REPARAM",
                       train_params_delta=2162198 - 2111283, deploy_params_delta=2061683 - 2061664,
                       module_ratio="2.09-3.31x",
                       note="the training graph carries the expanded branches and folds "
                            "to a single convolution; the deploy graph pays 19 anchor scalars")
HRA_GATE = dict(candidate="LREPEXPAND_HRA", versus="LREPEXPAND", floor=-0.39, improvement=0.39,
                noise=0.39, note="HRA optimisation must not hurt, gain reported if positive")
PRIMARY_CONTRAST = ("LREPEXPAND", "REPARAM")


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
    return dict(module=spec["module"], tar_variant=spec["tar"],
                decoder_variant="reparam", aggregate_mode="lorentz",
                prototype_pooling="lorentz", reparam_mode=spec["reparam_mode"],
                hra_opt=spec["hra_opt"])


def model_options(arm):
    spec = ARMS[arm]
    options = ["--module", spec["module"], "--tar-variant", spec["tar"],
               "--decoder-variant", "reparam", "--aggregate", "lorentz",
               "--prototype-pooling", "lorentz", "--reparam-mode", spec["reparam_mode"],
               "--selection-split", SELECTION]
    if spec["hra_opt"]:
        options += ["--hra-opt"]
    return options


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[arm]


def steps_for(arm):
    return MAX_STEPS


def batch_for(arm):
    return BATCH_SIZE


def pretrained_for(arm):
    return PRETRAINED


FORECAST_HOURS = {(arm, dataset): (2.8 if dataset.startswith("SYSU") else 3.0)
                  for arm, dataset in JOBS}
