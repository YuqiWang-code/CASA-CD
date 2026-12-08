"""Run1: does the TAR module in the current ``models/`` tree actually earn its place?

The current main line (``casa_minor_run7_manifold_pooling_v1``) pairs the
change-gated temporal attention reparameterisation (TAR, variant ``cg``) with
the Lorentz manifold context.  Run7 compared four combinations, not the pieces
of TAR itself, so "TAR works" currently means "the ``cg`` arm was the best of
four".  This round decomposes TAR into its four mechanisms and asks whether each
one carries a measurable part of the gain on the same trunk, the same context,
the same optimiser and the same seeds.

Arms (identical trunk / manifold context / protocol, two seeds, SYSU then LEVIR):

    TAR_CG          the current TAR: local-contrast inputs, change gate,
                    coarse-to-fine delta propagation
    TAR_DIFF        minimal TAR: a single 1x1 on |P-Q|, no gate, no contrast,
                    no propagation -- the control that keeps the same
                    "change evidence enters the fusion" role with the fewest
                    parameters
    TAR_SPP         Run1-era TAR: temporal reparameterisation plus a
                    four-kernel SPP block, no change gate
    TAR_SPP1        same, with the 1x1 kernel only (isolates the window size)
    TAR_NOCONTRAST  TAR_CG with the local-contrast inputs replaced by raw
                    features (same initial weights as TAR_CG)
    TAR_NOGATE      TAR_CG with the learned gate frozen at sigmoid(0) = 0.5
                    (same initial weights as TAR_CG, gate dropped at deploy)
    TAR_NOPROP      TAR_CG without the coarse-to-fine delta propagation
                    (same initial weights as TAR_CG)

The four ``cg`` family arms share a bit-identical initialisation except for the
factor being switched off, and the fixed-difference / SPP arms are the two TAR
designs the current tree replaced.  Every arm is built by the same constructor
in the same order from the same pretrained MobileNetV2, so the family
comparison is a controlled one-factor-at-a-time experiment rather than a
comparison across rounds.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("TARAB_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get(
    "TARAB_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run1"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("TARAB_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "TARAB_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-TAR-Ablation/Run1"))
PRETRAINED = Path(os.environ.get(
    "TARAB_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_tar_ablation_run1_v1"
# The trainer stamps its own frozen protocol id into run_manifest.json and
# result.json; the ablation identity lives in params.json/readiness.json.
TRAINER_PROTOCOL = "casa_pyramid_40k_testselect_heads_detail_v12r3"
# this round is authorized on physical GPU 0 only; set TARAB_GPUS to extend
GPUS = tuple(int(item) for item in os.environ.get("TARAB_GPUS", "0").split(","))
SLOTS = int(os.environ.get("TARAB_SLOTS", "2"))
HEADROOM = 1024
SEEDS = (2334, 2335)
SELECTION = "val"
MAX_STEPS = 40000
BATCH_SIZE = 32

# SYSU first, then LEVIR.
DATASETS = ("SYSU-CD-256", "LEVIR-CD-256")

# ``tar`` is the MultiScaleTAR variant; everything else is the Run7 manifold
# context, the reparameterised decoder and the same guide objective.
BASE_ARMS = {
    "TAR_CG": dict(tar="cg"),
    "TAR_DIFF": dict(tar="diff"),
    "TAR_SPP": dict(tar="spp"),
    "TAR_SPP1": dict(tar="spp1"),
    "TAR_NOCONTRAST": dict(tar="cg_nocontrast"),
    "TAR_NOGATE": dict(tar="cg_nogate"),
    "TAR_NOPROP": dict(tar="cg_noprop"),
}
BASE_ORDER = ("TAR_CG", "TAR_DIFF", "TAR_SPP", "TAR_SPP1",
              "TAR_NOCONTRAST", "TAR_NOGATE", "TAR_NOPROP")
# The protection gates are judged against the smallest TAR, so the comparison is
# "does the extra machinery cost tiny objects / edges?" and not "is the control
# weak?".
REFERENCE = "TAR_DIFF"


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
# The three same-weight isolates share the cg budget; the gate arm drops its
# 46,848 gate parameters at deploy.
_TRAINABLE = {"TAR_CG": 2111283, "TAR_DIFF": 1961771, "TAR_SPP": 2136115,
              "TAR_SPP1": 2113331, "TAR_NOCONTRAST": 2111283,
              "TAR_NOGATE": 2111283, "TAR_NOPROP": 2111283}
_DEPLOY = {"TAR_CG": 2061664, "TAR_DIFF": 1923424, "TAR_SPP": 2013536,
           "TAR_SPP1": 2001248, "TAR_NOCONTRAST": 2061664,
           "TAR_NOGATE": 2014816, "TAR_NOPROP": 2061664}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# Measured on the server for the Run7 manifold arms (batch 32, 256x256, FP32):
# CTRL 9.8 GiB, TAR_ONLY 10.4 GiB, HRA_ONLY 12.4 GiB, TAR_HRA 12.8 GiB.  The
# ablation arms reuse that trunk; each keeps >= 1 GiB of slack until the
# preflight measures it (prepare.py writes the measured value).
DEFAULT_RESERVATIONS = {
    "TAR_CG": 12800, "TAR_DIFF": 12400, "TAR_SPP": 13000, "TAR_SPP1": 12800,
    "TAR_NOCONTRAST": 12800, "TAR_NOGATE": 12800, "TAR_NOPROP": 12800,
}
BENCH = {arm: base_of(arm) for arm in ARMS}

# Pre-registered val contrasts, candidate minus reference, in percentage points.
# 0.36 pp is one noise unit for a single-axis contrast on this trunk; 0.39 pp is
# the historical trunk sigma.  Verdicts are per seed and per dataset, never
# averaged; ``LIMITS[name] = (SYSU threshold, LEVIR threshold)``.
CONTRASTS = (
    dict(name="change_gate", candidate="TAR_CG", versus="TAR_DIFF", minimum=0.36,
         noise=0.39, note="is the full change-gated TAR better than a minimal "
                          "fixed-difference TAR?"),
    dict(name="contrast_norm", candidate="TAR_CG", versus="TAR_NOCONTRAST",
         minimum=0.36, noise=0.39, note="does the local-contrast input normalisation help?"),
    dict(name="learned_gate", candidate="TAR_CG", versus="TAR_NOGATE",
         minimum=0.36, noise=0.39, note="does the learned change gate beat a constant gate?"),
    dict(name="propagation", candidate="TAR_CG", versus="TAR_NOPROP",
         minimum=0.36, noise=0.39, note="does coarse-to-fine delta propagation help?"),
    dict(name="pooling_window", candidate="TAR_SPP", versus="TAR_SPP1",
         minimum=0.36, noise=0.39, note="does the 3/5/7 window stack help over 1x1?"),
    dict(name="learned_temporal", candidate="TAR_SPP", versus="TAR_DIFF",
         minimum=0.36, noise=0.39, note="does the learned temporal mix help over a "
                                        "fixed difference, at equal pooling?"),
    dict(name="full_vs_spp", candidate="TAR_CG", versus="TAR_SPP", minimum=0.36,
         noise=0.39, note="guard: the current TAR may not lose to the Run1 TAR"),
)
LIMITS = {
    "change_gate": (0.36, -0.36),
    "contrast_norm": (0.36, -0.36),
    "learned_gate": (0.36, -0.36),
    "propagation": (0.36, -0.36),
    "pooling_window": (0.36, -0.36),
    "learned_temporal": (0.36, -0.36),
    "full_vs_spp": (0.36, -0.36),
}
# The round's headline verdict: TAR is *validated* when the full TAR beats the
# minimal TAR on the primary library for both seeds, at least two of the three
# mechanism isolates also pass (so the gain is attributable to a mechanism, not
# to extra capacity alone), the guard against the Run1 TAR holds, and the
# small-object / edge protections hold.  Anything missing is reported as
# "pending", never as a pass.
VALIDITY = dict(
    primary="change_gate",
    mechanisms=("contrast_norm", "learned_gate", "propagation"),
    guards=("full_vs_spp",),
    note="primary + at least two mechanism isolates + guard + protections",
)
PRIMARY_CONTRAST = ("TAR_CG", "TAR_DIFF")
FINAL_GATE = dict(versus="TAR_DIFF", minimum=0.36, other_dataset_floor=-0.36, noise=0.39)
GATES = {
    "TAR_CG": dict(versus="TAR_DIFF", minimum=0.36, noise=0.39,
                   note="does the current TAR beat the minimal TAR?"),
}
# Small-object protection on validation: the full TAR may not buy F1 by losing
# tiny-object recall or by raising background false positives, relative to the
# minimal TAR.  Judged per seed and per library.
SMALL_OBJECT_GATE = dict(stratum="1-16", coverage=0.5, versus=REFERENCE,
                         recall_floor=-1.0, background_fp_ceiling=0.05,
                         note="no F1/recall trade-off on tiny objects")
# Edge protection, same reference and per seed/library: BF1@2 may gain or lose
# up to one noise unit; BF1@1 may not lose more than one noise unit.
EDGE_GATE = dict(candidate="TAR_CG", versus=REFERENCE,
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
    return dict(module="manifold", tar_variant=spec["tar"], decoder_variant="reparam",
                context_seed=seed_for(arm), context_heads=1, support="mass",
                prototype_pooling="lorentz", aggregate_mode="lorentz")


# The Run7 trainer has no --ds-weights flag: deep supervision weights and the
# guide/retrieval weights are the frozen defaults of training_losses.
def model_options(arm):
    spec = ARMS[arm]
    return ["--module", "manifold",
            "--tar-variant", spec["tar"], "--decoder-variant", "reparam",
            "--support", "mass", "--prototype-pooling", "lorentz",
            "--aggregate", "lorentz", "--context-heads", "1",
            "--selection-split", SELECTION]


def seed_for(arm):
    return ARMS[arm]["seed"]


def reservation_for(arm):
    return DEFAULT_RESERVATIONS[base_of(arm)]


# Measured step/val time -> epochs (SYSU 375 steps/epoch, 107 epochs;
# LEVIR floor(7120/32) = 222 steps/epoch, 181 epochs = 40182 steps) plus a 20%
# margin.
FORECAST_HOURS = {(arm, dataset): (3.5 if dataset.startswith("SYSU") else 3.0)
                  for arm, dataset in JOBS}


def reservation_mib(arm):
    return DEFAULT_RESERVATIONS[base_of(arm)]


def steps_for(arm):
    return MAX_STEPS


def batch_for(arm):
    return BATCH_SIZE


def pretrained_for(arm):
    return PRETRAINED
