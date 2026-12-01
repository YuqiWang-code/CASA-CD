"""Run1: CASA-STRAC, change-aware compressed-KV cross-attention over the CASA trunk.

Run1 ended the hyperbolic/local-decomposition line: the Euclidean decomposition
was the useful part, and the geometry axis did not clear its own gate.  The
review asked for a different question: keep the 128x128 prediction dense, make
the finest head *sub-pixel* (SSR), and add one attention stage whose keys and
values are compressed by the change guide that the network already learns.  The
five arms isolate the SSR head, the attention stage, the guide-driven
compression and the reparameterised value source, one factor at a time.

Arms (same trunk, same guide, same protocol, two seeds, SYSU then LEVIR):

    LEGACY       Run1 guide-mode FineRefine, frozen as the same-round control
    REFINE       SSR only (semantic condition + bidirectional pair + raw detail)
    STRAC_FIXED  SSR + attention, checkerboard prototypes (guide not used)
    STRAC_PLAIN  SSR + attention, plain 1x1 value source
    STRAC_FULL   SSR + attention, guide-driven prototypes, reparameterised values

No arm is reused from Run1: the fairness of the matrix depends on every arm
being built by the same constructor in the same order from the same pretrained
MobileNetV2.  The round therefore runs all 20 jobs.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("STRAC_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get(
    "STRAC_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("STRAC_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "STRAC_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-STRAC/Run1"))
PRETRAINED = Path(os.environ.get(
    "STRAC_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_strac_run1_v1"
# this round is authorized on physical GPU 0 first; set STRAC_GPUS to use both
GPUS = tuple(int(item) for item in os.environ.get("STRAC_GPUS", "0").split(","))
SLOTS = int(os.environ.get("STRAC_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32
# attention knobs fixed for the whole round: the preflight decides the chunk
# size and checkpointing once, and every attention arm uses the same value.
CHUNK_WINDOWS = 8
ATTENTION_CHECKPOINT = False

# SYSU first, then LEVIR.
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

BASE_ARMS = {
    "LEGACY": dict(module="legacy", kv_mode=None, source_rep=None),
    "REFINE": dict(module="refine", kv_mode=None, source_rep=None),
    "STRAC_FIXED": dict(module="strac", kv_mode="fixed", source_rep="rep"),
    "STRAC_PLAIN": dict(module="strac", kv_mode="change", source_rep="plain"),
    "STRAC_FULL": dict(module="strac", kv_mode="change", source_rep="rep"),
}
BASE_ORDER = ("LEGACY", "REFINE", "STRAC_FIXED", "STRAC_PLAIN", "STRAC_FULL")
REFERENCE = "LEGACY"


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
# LEGACY is the frozen Run1 budget.  REFINE replaces the 3,009-parameter
# FineRefine with the 10,327-parameter SSR; the attention arms add STRAC on top.
_TRAINABLE = {"LEGACY": 2072276, "REFINE": 2079594, "STRAC_FIXED": 2096540,
              "STRAC_PLAIN": 2092060, "STRAC_FULL": 2096540}
_DEPLOY = {"LEGACY": 2025667, "REFINE": 2030422, "STRAC_FIXED": 2042758,
           "STRAC_PLAIN": 2042758, "STRAC_FULL": 2042758}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# 128x128 attention over 64 windows is chunked, so the activation peak stays
# close to the SSR arms; the reservation is provisional until the preflight
# measures it (prepare.py writes the measured value into scheduling.json).
# Measured on the server (batch 32, 256x256, FP32): LEGACY 9.5 GiB,
# REFINE 10.8 GiB, STRAC 12.4 GiB; each reservation keeps >= 1 GiB of slack.
DEFAULT_RESERVATIONS = {
    "LEGACY": 10600, "REFINE": 12200,
    "STRAC_FIXED": 13800, "STRAC_PLAIN": 13800, "STRAC_FULL": 13800,
}
BENCH = {arm: base_of(arm) for arm in ARMS}

# Pre-registered val gates.  ``minimum`` is the effect that counts as real.
# 0.39 pp is the trunk noise sigma, 0.59 pp is max(0.36, 1.5 sigma) for a
# module-level change, and 0.36 pp is one noise unit for a single-axis contrast.
GATES = {
    "REFINE": dict(versus="LEGACY", minimum=0.36, noise=0.39,
                   note="does the sub-pixel head alone beat the frozen control?"),
    "STRAC_FULL": dict(versus="REFINE", minimum=0.36, noise=0.39,
                       note="single axis: the attention stage on top of SSR"),
}
# Every pre-registered contrast, candidate minus reference.  Positive means the
# candidate is better.  Verdicts are per seed and per dataset, never averaged:
# ``LIMITS[name] = (SYSU threshold, LEVIR threshold)`` in percentage points and
# each of the 1024 possible (contrast, dataset, seed) cells has to clear it.
CONTRASTS = (
    dict(name="SSR", candidate="REFINE", versus="LEGACY", minimum=0.36, noise=0.39),
    dict(name="attention", candidate="STRAC_FULL", versus="REFINE", minimum=0.36, noise=0.39),
    dict(name="guide_prototypes", candidate="STRAC_FULL", versus="STRAC_FIXED",
         minimum=0.36, noise=0.39),
    dict(name="reparameterized_values", candidate="STRAC_FULL", versus="STRAC_PLAIN",
         minimum=0.36, noise=0.39),
    dict(name="final", candidate="STRAC_FULL", versus="LEGACY", minimum=0.59, noise=0.39),
)
LIMITS = {"SSR": (0.36, -0.36), "attention": (0.36, 0.36),
          "guide_prototypes": (0.36, 0.36),
          "reparameterized_values": (0.36, 0.36), "final": (0.59, -0.36)}
# Every candidate also has to clear the module-level gate against the control,
# and no arm may lose more than 0.36 pp on the other dataset.
FINAL_GATE = dict(versus="LEGACY", minimum=0.59, other_dataset_floor=-0.36, noise=0.39)
# The attention axis is judged on the primary library (both seeds positive) and
# the other library must not drop by more than one noise unit.
ATTENTION_GATE = dict(candidate="STRAC_FULL", versus="REFINE", minimum=0.36,
                      primary=DATASETS[0], other=DATASETS[1],
                      other_dataset_floor=-0.36, noise=0.39)
PRIMARY_CONTRAST = ("STRAC_FULL", "REFINE")
# Small-object protection gate on validation: a candidate must not trade F1 for a
# loss of tiny-object recall.  Deltas are candidate minus the control, in
# percentage points of the metric; ``recall_floor`` applies to both component and
# pixel recall of the 1-16 px stratum, ``background_fp_ceiling`` caps the increase
# of the background false-positive rate.  The gate has to hold per seed and per
# library, and the report always lists detected/total so 1 pp is not mistaken for
# statistical significance.
SMALL_OBJECT_GATE = dict(stratum="1-16", coverage=0.5, versus=REFERENCE,
                         recall_floor=-1.0, background_fp_ceiling=0.05,
                         note="no F1/recall trade-off on tiny objects")
# Edge protection, also per seed and per library: boundary F1@2 px must gain
# +0.36 pp on SYSU and may not lose more than 0.36 pp on LEVIR; BF1@1 px may not
# lose more than 0.36 pp on either library.  A tie on SYSU does not count as an
# edge gain.
EDGE_GATE = dict(candidate="STRAC_FULL", versus="LEGACY",
                 limits={"boundary_f1_2": (0.36, -0.36),
                         "boundary_f1_1": (-0.36, -0.36)},
                 radii=(1, 2), noise=0.39)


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
    options = dict(module=spec["module"], tar_variant="cg", decoder_variant="reparam",
                   context_seed=seed_for(arm))
    if spec["module"] == "strac":
        options.update(kv_mode=spec["kv_mode"], source_rep=spec["source_rep"],
                       chunk_windows=CHUNK_WINDOWS,
                       attention_checkpoint=ATTENTION_CHECKPOINT)
    return options


def model_options(arm):
    spec = ARMS[arm]
    options = ["--module", spec["module"],
               "--tar-variant", "cg", "--decoder-variant", "reparam",
               "--selection-split", SELECTION,
               "--ds-weights", "1,0.5,0.25,0.125"]
    if spec["module"] == "strac":
        options += ["--kv-mode", spec["kv_mode"], "--source-rep", spec["source_rep"],
                    "--chunk-windows", str(CHUNK_WINDOWS)]
        if ATTENTION_CHECKPOINT:
            options += ["--attention-checkpoint"]
    return options


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_for(arm):
    return DEFAULT_RESERVATIONS[base_of(arm)]


# Measured step/val time -> epochs (SYSU 375 steps/epoch, 107 epochs;
# LEVIR floor(7120/32) = 222 steps/epoch, 181 epochs = 40182 steps) plus a 20%
# margin.
FORECAST_HOURS = {(arm, dataset): ((2.8, 2.4) if base_of(arm) == "LEGACY"
                                   else (3.7, 3.3) if base_of(arm) == "REFINE"
                                   else (4.7, 4.2))[0 if dataset.startswith("SYSU") else 1]
                  for arm, dataset in JOBS}


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[base_of(arm)]


def steps_for(arm):
    return MAX_STEPS


def batch_for(arm):
    return BATCH_SIZE


def pretrained_for(arm):
    return PRETRAINED
