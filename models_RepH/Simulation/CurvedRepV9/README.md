# CurvedRepV9 仿真

RepH v9 探索性机制仿真：曲率可学的三支流形重参数化算子（T/S/H）与共曲率双曲判定头。
设计、公式、结果与限制见 [`../../docs/temporary/RepH/RepH_v9_双曲闭路平行移动与结构重参数化.md`](../../docs/temporary/RepH/RepH_v9_双曲闭路平行移动与结构重参数化.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `hyperbolic.py` | Lorentz 双曲几何：lift、测地中点、切向 log/pt、boost、邻域平行移动、闭路和乐、`exp_map`、局部归一化与可学曲率 `scales` |
| `operators.py` | `CurvedTriOp`（T/S/H_cyclic/H_comm 三支算子与 `folded_weights`）、`OldV9Op`、容量匹配的 `EuclideanOp` |
| `decision.py` | `HypProtoHead`（双曲原型 log-sum-exp）与 `HypPlaneHead`（测地平面有符号距离） |
| `tasks.py` | 合成任务的真实几何分数与重标记（J/J2/Jorth 及单机制任务 T/S/H/Hcomm） |
| `bench.py` | 训练/验证循环、AUC/Acc/F1 与 `learned_s` 记录 |
| `suite_runner.py` | 按 spec 并行运行 bench，跳过已有完整结果 |
| `verify_rep.py` | 几何恒等式、梯度和折叠的基本验证 |
| `verify_fold.py` | 部署折叠等价、逐支梯度、no-op 守卫与输出扰动验证 |
| `analyze_results.py` | 按任务/模型聚合各套件 JSON，写 `analysis.json`/`analysis.txt` |
| `make_figures.py` | 依据结果生成 `figures/*.png` |

## 复现

本地环境：Windows、`C:\Python314\python.exe`（CPU，torch 2.9.0+cpu）。

```powershell
cd models_RepH\Simulation\CurvedRepV9
C:\Python314\python.exe suite_runner.py --spec specs\sweep_main.json --out-dir results\sweep_main --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_curvature.json --out-dir results\sweep_curvature --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_heads.json --out-dir results\sweep_heads --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_roles.json --out-dir results\sweep_roles --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_jorth.json --out-dir results\sweep_jorth --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_ablation.json --out-dir results\sweep_ablation --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_attn.json --out-dir results\sweep_attn --workers 4
C:\Python314\python.exe suite_runner.py --spec specs\sweep_final.json --out-dir results\sweep_final --workers 4
C:\Python314\python.exe verify_rep.py
C:\Python314\python.exe verify_fold.py
C:\Python314\python.exe analyze_results.py --suite main --dir results/sweep_main
C:\Python314\python.exe make_figures.py
```

规范结果保存在 `results/sweep_*`（JSON、`analysis.json`、`analysis.txt`）以及 `results/verify_rep.json`、`results/verify_fold.json`；图为 `figures/fig_*.png`。所有套件使用相同训练协议（`n_train=384, n_val=192, steps=400, batch=16, hidden=64, lr=3e-3, lr_s=1e-2, seeds=0/1/2`，角色套件 seeds=0/1；默认 `G=2, d=4, hw=6`）。
