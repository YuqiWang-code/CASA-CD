# CASA-CurvedTriOp Run1 protocol

```text
protocol                    casa_curved_triop_run1_v1
datasets                    SYSU-CD-256, LEVIR-CD-256
arms                        ALL, NO_CURVED, NO_HRA, NO_BOTH
seed                        2334
selection_split             val  (independent TEST held out from selection)
test_primary_threshold      0.5
encoder                     MobileNetV2 pretrained (no cross-dataset init)
trainable_budget (M)        ALL 2.244530; NO_CURVED 2.111283;
                            NO_HRA 2.226708; NO_BOTH 2.093461
deploy_budget (M)           ALL 2.194399; NO_CURVED 2.061664;
                            NO_HRA 2.176577; NO_BOTH 2.043842
parallelism                 physical GPU 1 only; 2 slots; ALL-first barrier
GPU1 peak reserved (MiB)    ALL 15760; NO_CURVED 12198; NO_HRA 12870;
                            NO_BOTH 9244 (batch 32, 256x256, train; measured
                            2026-12-17 on GPU1); reservations ALL 17000 so
                            the two ALL jobs run sequentially, others pair
train_batch                 32
max_steps                   40000
context_heads               1
support                     mass
decoder                     reparam (DCR)
main head                   euc (shared 1x1 UPerNet-style deep supervision)
auxiliary heads             none (no --head plane/proto)
edge supervision            off
curved TAR                  cg_curved_all: ChangeGate + parallel CurvedTARStage
                            at all 4 scales; shared RepLocalBlock per scale;
                            one gate per scale (init logit -4.0, mixes pre
                            and delta); branch set TSH;
                            curvature=learn per group (3/4/12/40 groups, d=8);
                            initialised from train-split Q95 calibration;
                            attn=uniform; h_mode=cyclic
retrieval (HRA)             module=manifold, prototype_pooling=lorentz,
                            aggregate_mode=lorentz
```

## Pre-registered contrasts (single seed, exploratory)

| contrast | formula | nominal minimum (pp) | noise band (pp) |
|---|---|---:|---:|
| curved_with_hra | ALL − NO_CURVED | 0.36 | 0.32 |
| hra_with_curved | ALL − NO_HRA | 0.36 | 0.32 |
| curved_without_hra | NO_HRA − NO_BOTH | 0.36 | 0.32 |
| hra_without_curved | NO_CURVED − NO_BOTH | 0.36 | 0.32 |
| interaction | (ALL − NO_CURVED) − (NO_HRA − NO_BOTH) | 0.36 | 0.32 |

The thresholds are nominal/inherited from Run7 SYSU noise, not estimated from
this run. Negative/positive contrasts use F1 in percentage points on TEST from
the last complete TEST block of each job. A `|Δ| ≤ 0.32 pp` result is "inside
noise"; no claim of stable improvement follows from this single-seed ablation.

## Stage protocol

The Run1 runtime is the current working `models/` tree, packaged with the Run1
scripts and fingerprinted by SHA-256 in `runtime_manifest.json` and
`source_manifest.json`. `prepare.py` verifies the four arm budgets, CLI,
no-op guard, per-image TP/FP/FN shape, gradient carriers, on-device fold, and
calibrates per-group initial curvature from the train split before smoke
testing. The server runtime is frozen once staged; no model or script change
may be made after readiness without a new preflight.

Deployment semantics: `cg_curved_all` folds only the linear mixing of its
T/S/H curved branches. Local normalization, midpoint geometry, parallel
transport and holonomy in `CurvedTARStage` keep running at inference; the
ChangeGate path also remains present in the parallel arm. It is therefore a
foldable geometric re-parameterization / forward fusion, not a RepVGG-style
zero-cost conv fold.
