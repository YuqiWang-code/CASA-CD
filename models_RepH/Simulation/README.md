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
                 %     training/run_repopt、conv/run_conv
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

## 约定

- 流形 = 洛伦兹模型 `L^n(c)`，`c` 为曲率（`c→0` 退化为欧氏）；
- 块前向 = `log_o → 切空间仿射族 → exp_o`，折叠只在切空间做；
- 折叠一致性门槛：训练态与部署态输出最大绝对差 ≤ 1e-12；
- 每个脚本的 `both(fid, ...)` 同时写文件与屏幕，`fid=1` 时只写屏幕。
