# RepH v2（H-TAR / LGR-Rep / RMS / DC）实现与验证结论

> 日期：2026-12-12 · 任务书：`RepH_v2_H-TAR.md`（`docs/temporary/`）· 代码：`models_RepH/Code/`
> 范围：仅实现、单测与本机冒烟；**服务器 P1/P2 未启动**（GPU 被外部任务使用），未训练、未产生精度结论。

## 0. 结论速览

1. 任务书的 B1–B10 补丁全部落地：H/E 头部共享 1×1、A=B 严格恒等、逐位置 gate、midpoint+切空间一步法、LGR 收回（retraction）、Plain(8)/Rep(16) 同容量族、MatchedStep、RMS（动态/冻结）、DC 通路、九臂矩阵。
2. 验证：**34 项 pytest 全过**（R1–R7、T1、协议）；**15/15 臂全 CASANet 冒烟通过**，训练态 forward/backward 全参数梯度非零，`switch_to_deploy` 折叠最大差 **5.96e-8**（float32，主 logits）。
3. 每臂训练参数：ID 1,924,077；Plain 1,924,333（LGR 256）；Rep/MatchedStep 1,924,589（LGR 512）；Rep-RMS/Frozen 1,924,717（含 γ）；legacy 对照 2,047,125。部署后 LGR 无训练参数，仅折叠核 buffer（Rep 32 系数/尺度/组）。
4. 未执行：服务器 P1-A（5 臂 8K 步）/P1-B（7 臂）/P2（40K 三种子）——GPU0 3.4GB、GPU1 11.8GB 被占。任何精度/效率声明都需等真实训练与部署计时。

## 1. 实现（与任务书对应）

| 任务书 | 落点 |
|---|---|
| B1–B3：共享 1×1、A=B 恒等、逐位置 gate | `model/str_hyper_tar.py::HyperTARScale`（proj 共享；`normalize_future(XA+XB)`；`PixelGroupGate` 输入 `[M_s,a]`，参数 `∝ G×(d+2)`） |
| B4–B6：LGR 收回、切空间 boost、核位置 | `model/layers/lgr_geometry.py`（`project_tangent/retract/boost_spatial/inverse_boost`；主 8 + h2/v2/diag4，中心对齐 replicate pad，中心 = −Σ） |
| B7：RMS | `LGRLocal(rms="dynamic"/"frozen")`：`e_b=mean‖u_b‖²`、`α=γ/sqrt(1+e/τ²)`、τ=1、EMA 0.1；训练反传经 α，eval 用 running_e；deploy 折叠 ᾱ 入核 |
| B8：MatchedStep | `tar.kernel_parameters()` 只暴露 LGR 非中心核；train_CASA 新增优化器组 `lgr_matched_step`（lr_scale 0.5，wd 0） |
| B9：DC | `LGRLocal(dc=True)`：`V=P_X(Conv(X,K)+bO)` → `u=boost(X,Conv)−b·z_X`；E 版直接 `−b·X`；deploy 折叠 b 入 `dc_b` |
| B10：ID 无参数、Arm 表 | `build_local(...,"id") → None`；`REPH_ARMS` 15 项显式映射到 `(family,kind,rms,dc,matched_step)` |
| 数据/协议 | `train_CASA.py`：`build_loaders`（val-only 不建 test loader）、`--reph-arm`、`--val-only`、manifest `reph_config/test_evaluated`、resume 校验、`val_probe_result.json` |

## 2. 验证矩阵（本机，Python 3.14 + torch 2.9.0+cpu）

| 项 | 结论 |
|---|---|
| R1 参数拓扑 | 15 臂命名/参数数与任务书一致；ID 零参数 |
| R2 核位置 | 主支 8 邻、h/v/diag 位置与中心 −Σ 精确；槽位→邻域映射用标记张量验证 |
| R3 数据无泄漏 | val-only 只建 train+val；标准划分 train→test→val；`selection_split` 生效 |
| R4 交换/恒等/gate | A=B → `Y=lift(Z)` 位精度；交换对称；gate∈(1,2) 且逐位置变化 |
| R5 batch 独立性 | eval 下 batch=1 与 batch=4 逐点一致（≤1e-12） |
| R6 RMS | 动态版训练用当前 e、eval 用 running_e；冻结版首步缓存后不变 |
| R7 DC | 常数区上 DC 项精确抵消 H-boost 的常数平移（smooth≡smooth−ε）；E 版同理 |
| T1 折叠/gradcheck | 8 邻+中心零和核在常数点梯度为 0；FP64 折叠 ≤1e-12；gradcheck 相对误差 ≤2.6e-8；FP32 折叠 ≤2e-5 |
| 冒烟 | 15/15 臂：forward/backward、梯度非零（251–327 张量）、deploy 折叠 5.96e-8 |

复现（Windows 本机）：

```
cd models_RepH/Code
python -m pytest tests/ -q
python tools/smoke_reph_v2.py
```

## 3. 如实说明

- 折叠一致性 5.96e-8 为 **float32 主 logits** 的观测（任务书 T1 要求 FP64 ≤1e-10、FP32 ≤2e-5）；逐层 FP64 检查在 `tests/test_reph_v2.py::test_t1_fold_precision...`（1e-11）。
- `e-lgr-v2-plain-dc` 的欧氏 DC 为「空间向量直接减偏置」，H 版为「时空 boost 偏置」；两者已在单测与冒烟中分别验证。
- 服务器 P1 未运行：不得据此比较精度；P1-A/B 的门槛与判据见任务书 §9/§10，待 GPU 空出后按 `train_scripts/CASA-RepH/Run2_HTARv2_LGRRMS` 执行。
- 本目录未改 `models/`；旧 `.codex/STATE.md` 与仓库其他未提交改动未触碰。

## 4. 下一步清单

1. GPU 空出 → bootstrap + prepare（`--reph-arm` 十臂本地/服务器烟测）→ 先 P1-A 5 臂×2 库 8K 步 `--val-only`（seed 2333），核对 Δ_H、Δ_E 与 baseline 竞争力；
2. 通过再 P1-B 7 臂（含 RMS/step 消融）→ P2 40K 三种子（2334–2336）与 E-DCR；
3. 服务器端跑 `profile_CASA.py` 补「训练参数 / 部署参数 / fold MAC / 实测延迟 / 峰值显存」；
4. 结果回填本文件与 `models_RepH/Code/README.md`，再提交。

## 5. 交付文件

- 代码：`models_RepH/Code/model/layers/lgr_geometry.py`（新）、`model/str_hyper_tar.py`（重写）、`model/casa_net.py`、`train_CASA.py`、`tools/smoke_reph_v2.py`、`tests/test_lgr_geometry.py|test_lgr_deploy.py|test_hyper_tar.py|test_reph_v2.py|test_reph_protocol.py`
- 文档：本文件、`models_RepH/docs/temporary/RepH_v2_H-TAR.md`、README 臂表

## 6. 服务器 P1-A / P1-B 执行记录（2026-12-12）

- 环境：`/home/yqwang/miniforge3/envs/lsrep/bin/python3`（torch 2.14.0+cu132, cv2 5.0.0）；GPU1（GPU0 被外部占用）；2 槽并行；训练 8,000 步（8250 实际步/22 epoch）、batch 32、seed 2333、`--val-only`、`module=none`、DCR reparam。
- 暂存：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2/runtime/Code`（本地 `models_RepH/Code` 全量上传，57 文件）；checkpoints 至 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2/checkpoints/<DS>/<arm>`。
- 冒烟（6 步）：`e-tar-v2-id` SYSU 通过，val probe F1 0.7889，折叠 maxdiff 2.98e-7，binary 0；正式 8K 步因残留 checkpoint 目录（冒烟产物）被守卫拦截，已清理后重跑。
- P1-A（5 臂×2 库）当前结果（val probe，seed 2333）：

| 库 | arm | val F1 | 训练/deploy 参数 | deploy maxdiff |
|---|---|---:|---|---:|
| SYSU | legacy | 0.8109 | 2.047 M / 2.047 M | 9.5e-7 |
| SYSU | e-tar-v2-id | 0.8087（重跑） | 1.924 M | 4.8e-7 |
| SYSU | h-tar-v2-id | 0.8055 | 1.924 M | 4.2e-7 |
| SYSU | e-lgr-v2-plain | 0.8113 | 1.924 M | 7.2e-7 |
| SYSU | h-lgr-v2-plain | 0.8085 | 1.924 M | 3.0e-7 |
| LEVIR | legacy | 0.9070 | 2.047 M | 8.0e-7 |
| LEVIR | e-tar-v2-id | 0.9094 | 1.924 M | 1.1e-6 |
| LEVIR | h-tar-v2-id | 0.9097 | 1.924 M | 1.3e-6 |
| LEVIR | e-lgr-v2-plain | 0.9089 | 1.924 M | 1.2e-6 |
| LEVIR | h-lgr-v2-plain | 0.9081 | 1.924 M | 1.3e-6 |

- 单种子初步：SYSU Δ_H = +0.30 cp、Δ_E = +0.26 cp；LEVIR Δ_H = −0.16 cp、Δ_E = −0.05 cp。差异均在 ±0.3 cp 内，**未达到预注册的有效增益门**；与仿真 S3/S4 的"算子能力/学习收益消失"一致。P1-B 已开工（e-lgr-v2-rep SYSU 0.8059 < plain 0.8113）。
