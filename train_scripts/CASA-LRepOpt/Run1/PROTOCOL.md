# Run1 (CASA-LRepOpt) — RepOptimizer 式 Grad-Mult 重参数化 vs 多分支基线

本文件是 Run1 的预注册协议。臂、门限、选模口径与训练设置在首个任务启动前写入；
事后不得调低门限，也不得用 TEST 反推结构。

## 1. 本轮要回答的问题

结构重参数化（RepVGG/DBB 家族）的训练图把每个分支都实例化为卷积，只有折叠后的
部署图才是真正被使用的网络——训练参数与部署参数之间有一笔"临时开销"。RepOptimizer
(ICLR 2023) 论证：在 CSLA + 共享优化器框架下，**单卷积 + 常数梯度重数（Grad-Mult）**
可以复现"多分支梯度求和"的统计量，而不需要真的把分支实例化出来。

Run1 把这个论证移植到 CASA 主干：`MultiScaleTAR(cg)` / `DCR` 的每一个可折叠块
（3×3 深度卷积、1×1 逐点卷积、时相拼接投影、成对融合、SPP 空洞卷积）替换为
`model/str_lrepopt.py` 的 LRepOpt 单卷积；`GradMultAdam`（`train_CASA.py`）在 step
前把对应参数梯度乘以该块的分支重数。两臂部署网络**逐位同构**（同参数、同形状序列、
同算量、同延迟），因此任何精度差只能来自训练机制本身。

要回答：

1. **精度**：LREPOPT 是否不劣于 CTRL——两库 val F1 相对损失 ≤ 0.39 pp（一个噪声 σ）；
2. **效率**：训练图少 49,619 参数、可折叠块内 BN 全部取消，部署图逐位相同。
   多分支训练的梯度收益能否被一个常数梯度重数完全替代。

数学推导、折叠公式、边界伪影与仿真验证见
`models_RepH/docs/LRepVGG_v2_三任务改进与对比分析.md`（本仓库内，随 runtime 归档）。

## 2. 结构

共同底座（全部重新初始化，不复用任何 Run7 权重）：

```
A,B 256² → 共享 MobileNetV2 → 四级特征
        → MultiScaleTAR(cg) → T_s, D_s (64ch)   [CTRL: TemporalRep1x1+RepLocalBlock
                                                  LREPOPT: LRepTemporal1x1+LRepLocalBlock]
        → ManifoldContext（Lorentz barycenter，aggregate=lorentz, prototype_pooling=lorentz）
        → DCR 由粗到细 → d1 64ch@64²            [CTRL: RepPairFuse1x1+RepLocalBlock
                                                  LREPOPT: LRepPairFuse1x1+LRepLocalBlock]
        → head(1ch) → 多级输出 → 0.5 阈值
```

- LRepOpt 块与分支重数（训练期梯度乘数，`grad_mult_w` / `grad_mult_b` 常缓冲）：

| 块 | 参照结构 | 分支 | G_w | G_b |
|---|---|---|---|---|
| LRepDW3 | dw3+dw13+dw31+α·I（BN 各一支） | 4 | 4 | 3 |
| LRepPW1x1 | pw_main+pw2∘pw1+diag+α·I | 4 | 2 | 2 |
| LRepTemporal1x1 | proj_c+proj_s+proj_d（BN 各一支） | 3 | 3 | 3 |
| LRepPairFuse1x1 | fuse_c+fuse_s+fuse_d（BN 各一支） | 3 | 3 | 3 |
| LRepSPPBlock | dw 1/3/5/7 四支 + pw 一支 | dw4/pw1 | 4/1 | 4/1 |

- 折叠初始等价：LRepOpt 块初始化 = 对应多分支块的折叠闭式（kaiming+I，α=1，BN 校正），
  单元测试断言臂间初始化输出差 < 1e-3（实际 ~6e-6）。
- `GradMultAdam` 只放大 LRepOpt 卷积的梯度；CTRL 臂退化为标准 Adam，逐位一致。
  与 RepOptimizer 相同的诚实口径：Adam 吸收均匀缩放近似成立（eps 与耦合 L2 的一阶交互
  使等效不是逐位精确——这正是本轮实验要测的问题）。
- 部署图：两臂 `switch_to_deploy()` 后同为普通 Conv2d+bias 序列（形状逐一相同），
  CTRL 折叠 ≤2e-4 且二值差 0；LREPOPT 部署恒等（diff=0.0）。

## 3. 臂

| 臂 | `--module` | `--tar-variant` | `--reparam-mode` | 训练参数 | 部署参数 |
|---|---|---|---|---|---|
| CTRL | `manifold` | `cg` | `reparam` | 2,111,283 | 2,061,664 |
| LREPOPT | `manifold` | `cg` | `lrepopt` | 2,061,664 | 2,061,664 |

- 2 臂 × 2 seed (2334/2335) × SYSU/LEVIR = **8 项新训练**。不复用 Run7 权重：
  协议与代码树（46 文件回滚树 + LRepOpt 移植）不同，且两臂必须由同一构造顺序、
  同一 RNG 初始化；复用会破坏单因子对照。
- 两臂共同参数：`module=manifold, tar=cg, decoder=reparam, aggregate=lorentz,
  prototype_pooling=lorentz, context_heads=1, kv_hierarchy=flat, support=cell,
  freeze_tau=False, detail_head=False, edge-weight 0`。
- 部署参数相等（2,061,664 = 2,061,664）；训练参数差 49,619 全部来自可折叠块的
  训练期辅助参数（分支卷积 + BN）。

## 4. 训练协议（冻结）

- 数据：256²，RGB A/B 同步几何增广，mask `gray ≥ 128`；val 选模，test 阈值 0.5。
- 优化：Adam `lr 5e-4, betas(0.9,0.99), eps 1e-8`；poly `(1−step/total)^0.9` + 200 步 warmup；
  encoder/body 耦合 L2 `1e-4`，`context.*` Conv/Linear 解耦 `1e-4`，其余 0。
  LREPOPT 臂经 `GradMultAdam` 按上表放缩梯度；CTRL 臂同一优化器、无缓冲、等价标准 Adam。
- 损失：四级 BCE+Dice 加权 `1/.5/.25/.125`，guide 0.1（`raw_area_bce`）；无 retrieval/edge/detail 损失。
- 步数：40k 上取整，bs 32，`--num-workers 1`；seed 2334/2335，`context_seed=seed`。
- 选模：val F1@0.5，`>=` 更新 best；TEST 只在冻结后统一评价；test 侧 per-image TP/FP/FN
  （`--per-image-metrics` → `per_image_cm.npz`）归档。
- 只使用物理 GPU1；两槽并行不超实测显存；失败保留日志/权重，先定位再续训。

## 5. 预注册门限

| 门 | 条件 | 裁决 |
|---|---|---|
| 精度门（val，按 seed 配对） | 两库均满足 LREPOPT − CTRL ≥ −0.39 pp | 不劣；两 seed 同向为正且均值 ≥ +0.39 记为"改进" |
| 效率门（结构，预检断言） | LREPOPT 训练参数 == 部署参数；两臂部署参数相等且模块/形状序列逐位相同 | 训练图省 49,619 参数（2.35%），部署零回归 |
| 折叠一致性（预检） | CTRL 折叠 maxdiff ≤ 2e-4 且二值差 0；LREPOPT 部署恒等 | 强制 |
| no-op 守卫（预检） | GradMultAdam vs 标准 Adam 同数据 50 步输出差 > 1e-3 | 强制 |

- 0.39 pp 是 Run11 主干噪声 σ（Run13 协议同一口径）。
- 两 seed 反向/临界只补一次 seed 2336，不得用 TEST 触发补 seed；三 seed 全报。
- TEST 只描述不裁决；`selection_split=val`，manifest 记录 `independent_test=True`。
- 效率裁决不需要训练精度：即便精度门失败，参数/BN/部署三项结构结论仍成立并归档。

## 6. 预检（启动队列前）

1. `python -m pytest models/test_lrepopt.py -q`（无 pytest 时模块运行器）：折叠闭式、
   初始化等价、参数预算、Grad-Mult 倍率、no-op 守卫（50 步发散）、梯度进入、部署恒等。
2. `python train_scripts/CASA-LRepOpt/Run1/validate.py`：8 任务矩阵、CLI、两臂参数、
   部署图同构（形状序列相等）、折叠 ≤2e-4 且二值 0、真实 BCE 梯度非零。
3. `prepare.py --fold-device cuda`：单测 → validate → smoke → 折叠 → readiness。
4. 真机短跑（可选，仅健康检查，不用于选模、不续训）。

## 7. 产物与命令

- 输出：`/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/<arm>/<dataset>/`
  （`train_log.txt`、`result.json`、`per_image_cm.npz`、`run_manifest.json`、`deploy_check.json`）。
- 权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-LRepOpt/Run1/<arm>/<dataset>/`。
- 代码：`<runtime>/models` 与 `<runtime>/train_scripts/CASA-LRepOpt/Run1`，逐文件 SHA-256。

```bash
python train_scripts/CASA-LRepOpt/Run1/bootstrap.py
cd <runtime>/train_scripts/CASA-LRepOpt/Run1 && source environment.sh
python prepare.py --fold-device cuda
MINOR_GPUS=1 python pipeline.py            # 或 launch_remote.py 后台
```

裁决用 `compare.py`（val 配对、TEST 仅描述），汇总后用 `collect_results.py`
（`--tag CASA-LRepOpt --run Run1`）。
