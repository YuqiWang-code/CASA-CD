"""Run2: does the rebuilt Sym-CG TAR actually earn its place?

Run1 (``casa_tar_ablation_run1_v1``) decomposed the *old* change-gate TAR and
found that on SYSU no mechanism gate passed and the attention contribution was
about zero.  The model tree was then rebuilt around a strictly symmetric,
change-gated structure (``SymCGStage``): a ``|P - Q|`` change stream, a
``P + Q`` content stream whose gate reads only the change evidence, and a
coarse-to-fine closed loop with a gated refinement.  This round is the reduced
ablation that proves the rebuilt TAR works, on the same trunk, manifold context,
optimiser and seeds.

Arms (identical trunk / manifold context / protocol, two seeds, SYSU then LEVIR):

    SYMCG           the rebuilt TAR: symmetric change + content streams, a
                    learned change gate and the closed-loop propagation
    DIFF            the minimal control: a single 1x1 on |P-Q|, no gate, no
                    content stream, no propagation -- the fewest-parameter
                    "change evidence enters the fusion" role
    SYMCG_NOGATE    SYMCG with the gate frozen at sigmoid(0) = 0.5 (same
                    initial tensors, gate dropped at deploy)
    SYMCG_NOPROP    SYMCG without the closed-loop coarse-to-fine propagation
                    (same initial tensors, exactly the alpha = 0 baseline)

The three ``SYMCG`` family arms share a bit-identical initialisation except for
the factor being switched off (the constant-gate arm only zeroes its four gate
tensors), so the family comparison is a controlled one-factor-at-a-time
experiment rather than a comparison across rounds.
"""
import os
from pathlib import Path as _PlatformPath
from pathlib import PurePosixPath as _PosixPath

Path = _PlatformPath if os.name == "posix" or os.environ.get("TARAB_LOCAL_IO") else _PosixPath

ROOT = Path(os.environ.get(
    "TARAB_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2"))
RUNTIME = ROOT / "runtime"
DATA = Path(os.environ.get("TARAB_DATA", "/share_datasets/CD"))
CHECKPOINTS = Path(os.environ.get(
    "TARAB_CHECKPOINTS", "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-TAR-Ablation/Run2"))
PRETRAINED = Path(os.environ.get(
    "TARAB_PRETRAINED",
    "/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth"))
SCRIPTS = _PlatformPath(__file__).resolve().parent

PROTOCOL = "casa_tar_ablation_run2_v1"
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
    "SYMCG": dict(tar="cg"),
    "DIFF": dict(tar="diff"),
    "SYMCG_NOGATE": dict(tar="cg_nogate"),
    "SYMCG_NOPROP": dict(tar="cg_noprop"),
}
BASE_ORDER = ("SYMCG", "DIFF", "SYMCG_NOGATE", "SYMCG_NOPROP")
# The protection gates are judged against the minimal TAR, so the comparison is
# "does the extra machinery cost tiny objects / edges?" and not "is the control
# weak?".
REFERENCE = "DIFF"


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
# The three SYMCG-family arms share the SYMCG budget; the constant-gate arm drops
# its 16,640 gate parameters (4 stages x Conv2d(64->64)) at deploy.
_TRAINABLE = {"SYMCG": 2021047, "DIFF": 1973683,
              "SYMCG_NOGATE": 2021047, "SYMCG_NOPROP": 2021047}
_DEPLOY = {"SYMCG": 1970916, "DIFF": 1923808,
           "SYMCG_NOGATE": 1954276, "SYMCG_NOPROP": 1970916}
TRAINABLE_PARAMS = {arm: _TRAINABLE[base_of(arm)] for arm in ARMS}
DEPLOY_PARAMS = {arm: _DEPLOY[base_of(arm)] for arm in ARMS}
# Measured on the server for the Run7 manifold arms (batch 32, 256x256, FP32):
# CTRL 9.8 GiB, TAR_ONLY 10.4 GiB, HRA_ONLY 12.4 GiB, TAR_HRA 12.8 GiB.  The
# ablation arms reuse that trunk; each keeps >= 1 GiB of slack until the
# preflight measures it (prepare.py writes the measured value).
DEFAULT_RESERVATIONS = {
    "SYMCG": 12800, "DIFF": 12400, "SYMCG_NOGATE": 12800, "SYMCG_NOPROP": 12800,
}
BENCH = {arm: base_of(arm) for arm in ARMS}

# Pre-registered val contrasts, candidate minus reference, in percentage points.
# 0.36 pp is one noise unit for a single-axis contrast on this trunk; 0.39 pp is
# the historical trunk sigma.  Verdicts are per seed and per dataset, never
# averaged; ``LIMITS[name] = (SYSU threshold, LEVIR threshold)``.
CONTRASTS = (
    dict(name="content_context", candidate="SYMCG", versus="DIFF", minimum=0.36,
         noise=0.39, note="is the rebuilt Sym-CG TAR better than a minimal "
                          "fixed-difference TAR?"),
    dict(name="learned_gate", candidate="SYMCG", versus="SYMCG_NOGATE",
         minimum=0.36, noise=0.39, note="does the learned change gate beat a constant 0.5 gate?"),
    dict(name="propagation", candidate="SYMCG", versus="SYMCG_NOPROP",
         minimum=0.36, noise=0.39, note="does the closed-loop coarse-to-fine propagation help?"),
)
LIMITS = {
    "content_context": (0.36, -0.36),
    "learned_gate": (0.36, -0.36),
    "propagation": (0.36, -0.36),
}
# The round's headline verdict: the rebuilt TAR is *validated* when it beats the
# minimal TAR on the primary library for both seeds, both mechanism isolates
# (gate, propagation) also pass so the gain is attributable to a mechanism and
# not to extra capacity alone, and the small-object / edge protections hold.
# Anything missing is reported as "pending", never as a pass.
VALIDITY = dict(
    primary="content_context",
    mechanisms=("learned_gate", "propagation"),
    guards=(),
    note="primary + both mechanism isolates + protections",
)
PRIMARY_CONTRAST = ("SYMCG", "DIFF")
FINAL_GATE = dict(versus="DIFF", minimum=0.36, other_dataset_floor=-0.36, noise=0.39)
GATES = {
    "SYMCG": dict(versus="DIFF", minimum=0.36, noise=0.39,
                  note="does the rebuilt TAR beat the minimal TAR?"),
}
# Small-object protection on validation: the full TAR may not buy F1 by losing
# tiny-object recall or by raising background false positives, relative to the
# minimal TAR.  Judged per seed and per library.
SMALL_OBJECT_GATE = dict(stratum="1-16", coverage=0.5, versus=REFERENCE,
                         recall_floor=-1.0, background_fp_ceiling=0.05,
                         note="no F1/recall trade-off on tiny objects")
# Edge protection, same reference and per seed/library: BF1@2 may gain or lose
# up to one noise unit; BF1@1 may not lose more than one noise unit.
EDGE_GATE = dict(candidate="SYMCG", versus=REFERENCE,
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
