# CALE_GroupRep — 双曲公共信息聚合（Grouped Lorentz common-information aggregation）

对应设计说明：`models_RepH/docs/temporary/CALE/CALE_1.md`。
基准提交：`1c86d4a`（`ILSR-LC_v3` 完成）。本目录不修改 `models/` 与 `models_RepH/Code/`，不做正式训练，不使用测试集。

## 结构

```
CALE_GroupRep/
├── core/
│   ├── geometry.py     Lorentz 几何（lift / q_form / normalize / 稳定距离 / 径向-正交分解 / chord 界）
│   └── metrics.py      并列感知 AP/AUROC（与 sklearn 交叉核对）、micro/macro、空图统计
├── tests/
│   └── check_core.py   R2 数值验收（身份、等距、三角不等式、FP32 误差、sklearn 一致性）
├── cale_g1_learn.py    G1 短训练探针（7 臂 × 5 种子 × 2 数据集，冻结 S4 特征）
├── pack_server.py      把 core + 任务脚本打包成单文件上传服务器执行
├── results/
│   ├── metrics_reaudit.csv     R1 逐图逐尺度指标（Euclidean / cosine / Lorentz / 旧错误路径）
│   ├── feature_stats.csv       R1 标签统计（半径、变化/未变化差异范数、径向占比）
│   ├── r1_summary.txt          R1 汇总
│   └── r2_checks.txt           R2 验收记录
└── figures/                    （图由任务脚本生成）
```

## 服务器产物

```
/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/cale/
├── r1/{metrics_reaudit.csv,feature_stats.csv,run_meta.json}
├── r2/r2_checks.txt
├── cache/{dataset}_{split}_s4.npz      冻结 S4 特征（320×64 站点）
└── g1/g1_runs.csv                       G1 训练网格结果
```

## 复现

```bash
# R1（服务器，GPU/CPU 均可，约 3 分钟）
python pack_server.py ../../../outputs/remote_cmds/cale_r1_reaudit.py ../../../outputs/remote_cmds/bundle_cale_r1.py
CASA_REMOTE_PYTHON=/home/yqwang/miniforge3/envs/casacd/bin/python \
  python ../../../outputs/remote_cmds/run.py ../../../outputs/remote_cmds/bundle_cale_r1.py 900

# R2（本地或服务器）
python tests/check_core.py

# G1（服务器后台）
scp g1_script.py <server>:.../cale/g1/
nohup setsid /home/yqwang/miniforge3/envs/casacd/bin/python -u g1_script.py > g1.log 2>&1 &
```

## G1 协议（预注册）

- 冻结编码器：Run7 CTRL，S4 特征 320×8×8（64 站点/图），标签 coverage>0.5；
- 7 臂：E-Fixed、H-Fixed、E-Learn、H-Learn、E-Learn-Scale、H-Learn-Scale、Pixel-D；
- Adam lr=1e-2 固定，600 步，batch=2 图对（128 站点），种子 2333–2337；
- 验证集只用于报告（无早停、无学习率选择）；主指标 per-image AP 的 macro（正样本图）+ micro AP/AUROC；
- 门槛（预注册）：组内 H 与 E 的配对差 |Δ| ≤ 0.5pp 视为非劣，超过且方向稳定（≥4/5 种子）才算几何优势。

## G1/G2/G3/G4 结果（2026-12-12）

结论与完整读数见 `models_RepH/docs/temporary/ILSR/CALE_GroupRep_结论.md`。

- **G1（学习型度量，val macro AP，5 种子）**：SYSU H-Learn 0.7416 vs E-Learn 0.7339（4/5）；LEVIR 0.9259 vs 0.8872（4/5）。学习投影显著优于冻结距离（+0.77/+3.9pp）。
- **G2（分组聚合，val macro AP）**：SYSU H-Group 0.7334 vs E-Group-Positive 0.7527（5/5，欧氏更优）；LEVIR 0.9196 vs 0.9194（打平）；聚合比逐像素 +7.6–38pp。
- **G3（静态折叠）**：分支路径==折叠路径 FP64 2.2e-16、FP32 1.2e-7；质量守恒、非负、q>0。
- **G4（解析 MAC）**：分组部署 21,056 MAC/站点（折叠核 576/site），≈1.45×HRA-DW3、0.016×3×3 64ch 卷积。

命令：

```bash
python cale_g1_learn.py --dataset SYSU-CD-256 --split val --run      # 本地/服务器同接口
python cale_g2_agg.py --dataset SYSU-CD-256 --split val --run
python cale_g3_fold.py
```

G2 的服务器运行：`pack_server.py cale_g2_agg.py bundle_cale_g2.py` → `push_file.py` → `launch_remote.py`（GPU0/1 均可，约 3 分钟/数据集）。
