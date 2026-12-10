# ILSR MATLAB 仿真（内在 Lorentz 共享重参数化）

本目录是 `docs/temporary/ILSR/ILSR_研究设计与MATLAB仿真方案.md` 的仿真实现，覆盖 S1–S8。
全部实验只用 MATLAB R2022a（无工具箱、无 GPU、无 ImageNet），CPU double 为主，S2/S7/S8 另测
single 精度。

**研究问题**：能否用一组保持 Lorentz 流形的几何变换（恒等 / 旋转 / boost）构造可严格折叠的
多分支参数化，在训练时获得真实收益，并通过选择性收缩改善轻量变化检测？

**一句话答案**（详见 `docs/temporary/ILSR/ILSR_仿真结论.md`）：
折叠在数学与数值上都成立（FP64 1e-16 量级），但“展开训练”在无分支内非线性时不产生任何收益
（S5 中展开与折向前向逐位相同）；本协议下双曲等距相对欧氏正交没有可测收益（S6），唯一可归因的
几何效应是正权重融合带来的非扩张性收缩，而它在无约束时容易退化为整体收缩。

## 目录

```text
ILSR/
├── run_all.m                 % 一键复现：run_all / run_all('math'|'train'|'task'|'deploy')
├── core/                     % 几何、折叠、训练所需的全部函数（无脚本，均可被实验脚本调用）
│   ├── lorentz_lift.m  lorentz_normalize.m  lorentz_dist.m  lorentz_dist2.m  lorentz_J.m
│   ├── lorentz_rotation.m  rotation_givens.m  rotation_cayley.m  lorentz_boost.m
│   ├── cayley_backward.m  boost_backward.m  normalize_backward.m  ilsr_backward.m
│   ├── ilsr_build.m  ilsr_expand.m  ilsr_fold.m  ilsr_init_params.m
│   ├── sample_lorentz.m  check_geometry.m
│   ├── s5_*.m                 % 训练（分组前向/反向、字典、锥内步长、Adam、可行性检查）
│   └── write_csv.m  num_str.m  auc_score.m  rank_data.m  spearman_corr.m  softmax_logits.m
├── experiments/
│   ├── s1_geometry_fold.m    % 几何合法性与严格折叠
│   ├── s2_stability.m        % FP32/FP64、半径、快度、维度的数值边界
│   ├── s3_negative_controls.m% N1–N7 负控制
│   ├── s4_selectivity.m      % 非扩张、各向异性、单温度不可替代
│   ├── s4b_theorem4.m        % 定理 4 的大样本数值检验（450 万点对）
│   ├── s5_train.m            % 13 个 arm 的同函数族训练对照
│   ├── s6_retrieval.m        % HRA 式合成检索
│   ├── s7_conv_fold.m        % 可折叠 Lorentz 邻域卷积
│   ├── s8_cost.m             % 参数、MAC、实测计时
│   └── s5_gradcheck.m        % 手写反向的有限差分抽查
└── results/                  % 全部 CSV / TXT / PNG 与 manifest.json
```

## 运行

```bash
cd models_RepH/Simulation/ILSR
# Windows / MSYS，MATLAB R2022a：
"D:/matlab/R2022a/bin/matlab.exe" -batch "run_all('math')"    # S1–S4b，约 10 min
"D:/matlab/R2022a/bin/matlab.exe" -batch "run_all('train')"   # S5，约 25 min
"D:/matlab/R2022a/bin/matlab.exe" -batch "run_all('task')"    # S6，约 3 min
"D:/matlab/R2022a/bin/matlab.exe" -batch "run_all('deploy')"  # S7–S8，约 2 min
```

所有随机数由固定种子流产生（S1 种子 2334–2338；S5 选模种子 2334 + 拟合种子 5300–5303；
S6 生成种子 8001–8005），数据与初始化使用独立流。结果文件为增量写入，单次运行崩溃不会丢已算行。

## 结果索引（`results/`）

| 文件 | 内容 |
| --- | --- |
| `fold_errors.csv` | S1：30 个配置的群约束误差、折叠最大差、流形误差、距离误差、pass |
| `stability.csv` | S2：1440 行（d×ρ×快度×权重×分支数×精度），含 cond、q 三种算法误差、折叠/精度误差、拒绝率 |
| `negative_controls.csv` | S3：N1–N7 的测量值 |
| `selectivity.csv`, `temperature_fit.csv` | S4：收缩比、各向异性、单温度拟合 |
| `theorem4_nonExpansion.csv` | S4b：1800 个随机正权重矩阵 × 50 点对的距离比 |
| `s5_runs.csv` | S5：130 次训练（arm×维度×种子×lr），含收敛步数与 wall time |
| `s6_retrieval.csv` | S6：240 行（arm×噪声×变化强度×种子），AUC/召回/伪误检/熵 |
| `s7_fold.csv`, `s7_fold_diag.csv` | S7：64 行（32 配置-精度 + 32 边界/结构诊断 + 计时） |
| `s8_cost.csv`, `s8_build.csv` | S8：48 行计时/参数/MAC，48 行离线折叠矩阵构建计时 |
| `*.png` | S2 稳定性、S4 选择性/Poincaré、S5 曲线、S6 AUC、S7 折叠示意 |
| `*.txt` | 每个实验的自解释摘要（含命令与口径说明） |
| `manifest.json` | 运行环境、种子、文件清单 |

## 口径与坑

- **折叠等价性要按“预归一化求和再统一归一化”比较**：两条路径的归一化必须完全相同，否则
  `S = ΣwL X` 与 `M X` 的比较没有意义（文档 §3.3 的口径）。
- **FP64 门槛 1e-12，FP32 门槛 2e-4 / 相对 1e-5**，二者不通用；S2 给出了 FP32 的安全半径。
- **padding 必须训练/部署一致**：S7 用 replicate(训练) vs origin(部署) 给出 5.05e-2 的全图差。
- **分支内先归一化会破坏折叠**（质量因子不可丢）：S7 负控制，差 7.0e-3。
- MATLAB 在 MSYS bash 下中文报错是 GBK 乱码，`grep` 不到；排查时先 `python` 以 gbk 解码日志。
- 共享主机计时波动大：S7/S8 用 `timeit` 中位数取 3 次最小值，且明确标注“不可外推 GPU 延迟”。
