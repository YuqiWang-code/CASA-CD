# CASA-DualStream / Run1

## Assignment

Four clean ablation arms, two datasets, one seed, eight independent 40,000-step
jobs on the authorized physical GPU 1:

| arm | module | decoder | meaning |
|---|---|---|---|
| `FULL` | `dualstream` | `dcr` | symmetric/antisymmetric streams + hyperbolic dual-bank retrieval + DCR |
| `WO_DUALSTREAM` | `encoder` | `dcr` | w/o DualStream: concat + 1x1 per scale, DCR kept |
| `WO_DCR` | `dualstream` | `plain` | w/o DCR: DualStream kept, plain parameter-free upsampling decoder |
| `BASE` | `encoder` | `plain` | w/o DualStream and w/o DCR |

Datasets: `SYSU-CD-256` then `LEVIR-CD-256`. Selection split is `val` (independent
test); the test threshold is 0.5. Every job records deploy folding, per-image
TP/FP/FN (`per_image_cm.npz`) and a `TEST RESULTS` block.

## Remote layout

- data: `/share_datasets/CD/{SYSU-CD-256,LEVIR-CD-256}`
- pretrained: `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`
- outputs: `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1/<arm>/<dataset>`
- checkpoints: `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run1/<arm>/<dataset>`
- runtime: `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1/runtime`

## Commands

```bash
# local: run CPU model/data tests and validation
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run1/validate.py

# remote: stage models+scripts, then preflight
cd train_scripts/CASA-DualStream/Run1
python bootstrap.py
ssh ... 'cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1/runtime/train_scripts/CASA-DualStream/Run1 && source environment.sh && python prepare.py --fold-device cuda'

# remote queue (GPU 1, two slots, memory-gated; --dry-run only prints the plan)
source environment.sh
python pipeline.py --dry-run
python pipeline.py            # use --resume after an interruption

# after completion, locally
python train_scripts/CASA-DualStream/Run1/collect_results.py
```

Run1 已完成 8/8（2026-12-18，seed 2334，val 选模）：结果表与结论见根 `README.md`；
TXT 快照在 `docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt`。

`pipeline.py` only starts a job when free memory minus 1024 MiB covers that arm's
reservation; if GPU 1 is occupied by unrelated work it waits without touching
other processes. Existing Run7/CurvedTriOp processes are not stopped or reused.

## Design reference

The complete architecture/experiment record is
`docs/temporary/CASA-DualStream_Run1_models改造设计.md`. The clean tree retains
only the four combinations above; old Run7/CurvedTriOp switches are deliberately
absent.
