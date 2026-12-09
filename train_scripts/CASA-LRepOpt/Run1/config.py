"""Run1 (CASA-LRepOpt): RepOptimizer-style Grad-Mult re-parameterization vs the multi-branch baseline.

The multi-branch structural re-parameterization (RepVGG/DBB family) spends its
parameters twice: the training graph carries one convolution per branch, and
only the folded deploy graph is what users run.  RepOptimizer (ICLR 2023)
showed that under the ``CSLA + shared optimizer`` argument a single convolution
plus a constant gradient multiplicity (Grad-Mult) reproduces the summed-branch
gradient statistics without ever materialising the branches.

Run1 ports that argument to the CASA trunk: every foldable block of
``MultiScaleTAR(cg)`` / ``DCR`` is replaced by its single-convolution LRepOpt
counterpart (``model/str_lrepopt.py``) whose gradients are multiplied by the
branch multiplicity inside ``GradMultAdam`` (``train_CASA.py``).  The deployed
networks of the two arms are identical by construction, so any accuracy
difference is attributable to the training mechanism alone.

Arms (manifold/cg trunk, two seeds, SYSU then LEVIR):

    CTRL     multi-branch structural re-parameterization (Run7 TAR_HRA config)
    LREPOPT  single-convolution Grad-Mult equivalent; train params == deploy params

Both arms share one ManifoldContext and are initialised by the same constructor
in the same RNG order, so the matrix is a single-factor comparison.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("MINOR_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get("MINOR_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("MINOR_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "MINOR_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-LRepOpt/Run1"))
PRETRAINED = Path(os.environ.get(
    "MINOR_PRETRAINED", "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_lrepopt_run1_v1"
# this round is authorized on physical GPU 1 only
GPUS = tuple(int(item) for item in os.environ.get("MINOR_GPUS", "1").split(","))
SLOTS = int(os.environ.get("MINOR_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32

# SYSU first, then LEVIR (project convention).
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

BASE_ARMS = {
    "CTRL": dict(module="manifold", tar="cg", reparam_mode="reparam"),
    "LREPOPT": dict(module="manifold", tar="cg", reparam_mode="lrepopt"),
}
BASE_ORDER = ("CTRL", "LREPOPT")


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

# Measured by the local CPU audit (validate.py) and re-checked by prepare.py:
# LREPOPT removes exactly the 49,619 training-auxiliary parameters of the
# foldable blocks; the deployed network is identical (same count, same shapes).
_TRAINABLE = {"CTRL": 2111283, "LREPOPT": 2061664}
_DEPLOY = {"CTRL": 2061664, "LREPOPT": 2061664}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# The manifold/cg trunk ran two slots per 32 GiB card in Run7; 12 GiB per job
# keeps the reservation honest without changing batch size or slot count.
DEFAULT_RESERVATIONS = {arm: 12000 for arm in ARMS}

# Pre-registered val gates.  0.39 pp is the Run11 trunk noise sigma.
# Accuracy: LREPOPT must not lose more than one noise unit vs CTRL on either
# library; a mean gain of at least one noise unit with both seeds positive is
# reported as an improvement, otherwise the arm is "no worse, cheaper graph".
ACCURACY_GATE = dict(candidate="LREPOPT", versus="CTRL", floor=-0.39, improvement=0.39,
                     noise=0.39,
                     note="non-inferiority on both datasets, seed-paired on val")
EFFICIENCY_GATE = dict(candidate="LREPOPT", versus="CTRL",
                       train_params_saved=2111283 - 2061664, deploy_params_delta=0,
                       note="training graph carries 49619 fewer parameters and no BN; "
                            "the deployed network is identical by construction")
PRIMARY_CONTRAST = ("LREPOPT", "CTRL")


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
                prototype_pooling="lorentz", reparam_mode=spec["reparam_mode"])


def model_options(arm):
    spec = ARMS[arm]
    return ["--module", spec["module"], "--tar-variant", spec["tar"],
            "--decoder-variant", "reparam", "--aggregate", "lorentz",
            "--prototype-pooling", "lorentz", "--reparam-mode", spec["reparam_mode"],
            "--selection-split", SELECTION]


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
