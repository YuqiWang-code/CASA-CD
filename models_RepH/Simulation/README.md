# Simulation —— 洛伦兹结构重参数化 MATLAB 仿真

## 目录结构

```
Simulation/
├── core/       几何原语：exp/log 映射、距离、Einstein 中点、boost、群误差
├── repvgg/     v1：向量层 RepVGG 折叠等价性（run_repvgg.m，8 个实验）
├── training/   v2：训练动力学与 LRepOpt
│   ├── train_layers.m          共享训练库（8 种模式，切空间仿射族 SGD）
│   ├── run_training_ablation.m 任务1：多分支训练收益消融
│   ├── run_speed.m             任务1：固定/最优 lr 收敛速度
│   ├── run_speed2.m            任务1：mini-batch 预条件收益与 lr 鲁棒性
│   └── run_repopt.m            任务3：LRepOpt（Grad Mult）等价性与质量对比
├── expand/     v3：LRepExpand（双曲锚 + 多支路展开；run_expand.m，4 个实验）
│   ├── expand_init.m          训练图初始化（dw3/pw1x1/temporal/pairfuse/spp）
│   ├── expand_forward.m       训练图前向：v=Σ分支 → sinhc 锚（洛伦兹指数空间部）
│   ├── expand_apply_branch.m  单分支前向（conv/差异/低秩/法向/对角/boost）
│   ├── expand_branches.m      各分支单独输出（知识分析）
│   ├── expand_fold.m          折叠：BN 冻结折入 + pad/膨胀嵌入 + fan/boost/diff 代数
│   ├── expand_deploy.m        部署图前向（单核 + 同一 sinhc 锚）
│   ├── expand_count.m         训练/部署参数量统计
│   └── run_expand.m           E1 可合并性 / E2 参数比 / E3 折叠等价 / E4 知识提取
├── conv/       v2：切空间卷积（任务2）
│   ├── conv2d_forward.m        通用卷积（循环实现）
│   ├── compose_kernels.m       DBB 变换 III（1×1∘k×k 组合）
│   ├── compose_bias.m          DBB Eq(13) 偏置传播
│   ├── pad_kernel.m            DBB 变换 VI（中心放置）
│   ├── scale_kernel.m          逐通道核缩放
│   ├── bn_map.m                批统计 BN
│   ├── avgpool_same.m          均值池化（count_include_pad=True）
│   ├── repconv_init.m          六分支块初始化
│   ├── repconv_forward.m       训练态前向（分支+BN+α 和+exp）
│   ├── repconv_fold.m          折叠为单个 5×5 稠密核
│   ├── repconv_deploy.m        部署态前向
│   └── run_conv.m              任务2 实验（C1–C6）
├── results/    全部结果 TXT 与 PNG（不入 git）
└── run_all.m   一键运行 v1+v2 全部仿真
```

## 运行方式

在 MATLAB 中：

```matlab
cd('F:\Code_Repositories_2\CursorCode\CASA-CD\models_RepH\Simulation')
run_all          % 或单独运行 repvgg/run_repvgg、training/run_training_ablation、
                 %     training/run_repopt、conv/run_conv、expand/run_expand
```

无第三方依赖；结果写入 `results/`：

| 文件 | 来源 | 内容 |
| --- | --- | --- |
| `results_summary.txt`, `stability.png` | repvgg/run_repvgg.m | v1 折叠等价/开销/不可折叠性/曲率稳定性 |
| `toy_training_summary.txt`, `training.png` | （v1 玩具训练归档输出） | v1 玩具训练原始记录 |
| `ablation_summary.txt`, `ablation.png` | training/run_training_ablation.m | 任务1 训练收益消融 |
| `speed_summary.txt` | training/run_speed.m + run_speed2.m | 任务1 收敛速度、mini-batch 预条件、lr 鲁棒性 |
| `repopt_summary.txt` | training/run_repopt.m | 任务3 LRepOpt 等价与质量 |
| `conv_summary.txt` | conv/run_conv.m | 任务2 切空间卷积折叠 |
| `expand_summary.txt` | expand/run_expand.m | v3 LRepExpand：可合并性表、参数比 2–3.3×、折叠 ≤3.7e-14、分支知识（方向/小目标/多尺度/折叠保留） |

## 约定

- 流形 = 洛伦兹模型 `L^n(c)`，`c` 为曲率（`c→0` 退化为欧氏）；
- 块前向 = `log_o → 切空间仿射族 → exp_o`，折叠只在切空间做；
- 折叠一致性门槛：训练态与部署态输出最大绝对差 ≤ 1e-12；
- 每个脚本的 `both(fid, ...)` 同时写文件与屏幕，`fid=1` 时只写屏幕。

## ILSR（2026-12 新增，独立子目录）

`ILSR/` 是按 `docs/temporary/ILSR/ILSR_研究设计与MATLAB仿真方案.md` 实现的完整 Lorentz 坐标
多分支重参数化仿真（S1–S8），**与上面的切空间族（`log_o → 仿射 → exp_o`）不是同一套约定**：
ILSR 直接在环境坐标 `(t, z)` 上做矩阵融合，只保留统一的 Lorentz 归一化，因此没有 `log/exp` 往返。

```bash
cd models_RepH/Simulation/ILSR
"D:/matlab/R2022a/bin/matlab.exe" -batch "run_all('math')"   # 或 'train' / 'task' / 'deploy' / 'all'
```

结果与口径见 `ILSR/README.md`；结论见 `models_RepH/docs/temporary/ILSR/ILSR_仿真结论.md`。
一句话：折叠本身严格成立（FP64 1e-16），但“展开训练有收益”不成立（同函数族内逐位相同），
双曲等距相对欧氏正交在合成检索中无可测收益。
