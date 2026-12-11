# ILSR-LC v2: 修复后的学习实验与局部参考几何（PyTorch + MATLAB）

本目录对应第二阶段任务：修复 LC4/LC5 的实验错误，重新建立可信的学习实验；
并研究“局部 Lorentz 参考系下的对比分支”（ILSR-LC-LR）。**不修改**
`models/`、`models_RepH/Code/`，所有内容为独立仿真。

## 目录

```
core/          Lorentz 几何、结构化卷积（展开/折叠）、数据、训练与指标
experiments/   LC4-R（算子学习/结构恢复）、LC5-R（合成变化检测）、分析脚本
checks/        验收检查 A–J：几何合法性、折叠等价、初始化匹配、梯度、批梯度一致
matlab/        LR1 局部参考几何、LR2 背景抑制、LR3 严格折叠（MATLAB）
results/       CSV、汇总、训练日志
figures/       图
```

## 关键设计

- 结构化卷积：`S = B_mu A + R B_mu B`，`A=conv(X,a)`，`B=conv(X,b)`；全局参考时 `B_mu=I`，
  局部参考时 `B_mu` 由中心像素 `mu=X(p)` 给出。部署阶段保留输入依赖的 `B_mu`，
  可折叠的是静态多分支卷积（`a,b` 两个 3x3 核），而不是几何变换本身。
- 局部参考性质：单对特征 `C_LR=N(O+R B_x y)` 满足 `rho=d_L(x,y)/2`（与全局位置无关）。
- 单分支/多分支初始化通过“折叠核逆参数化”严格匹配；`checks/verify.py` 验证输出差 ≤ 1e-15（FP64）。
- H-Plain-LC 与 H-Rep-LC 共享同一部署函数族（`kt=a+b, ks=a-b`，`kt>=|ks|`）。

## 复现

```bash
cd models_RepH/Simulation/ILSR_LC_v2
python checks/verify.py                      # A–J 检查
python experiments/run_lc4r.py               # LC4-R t1+t2
python experiments/run_lc5r.py               # LC5-R
python experiments/analyze_v2.py             # 配对差值（→ results/analysis_learning.md）

cd matlab
"D:/matlab/R2022a/bin/matlab.exe" -batch "lr1_local_reference"
"D:/matlab/R2022a/bin/matlab.exe" -batch "lr2_background"
"D:/matlab/R2022a/bin/matlab.exe" -batch "lr3_fold"
"D:/matlab/R2022a/bin/matlab.exe" -batch "lr4_response"
```

## 结果

`results/` 下：`lc4r_t1.csv`、`lc4r_t2.csv`、`lc5r_runs.csv`、`analysis_learning.md`、
`lr1_*`/`lr2_*`/`lr3_*`（MATLAB 输出）。详见
`models_RepH/docs/temporary/ILSR/ILSR-LC第二阶段_实验修复与局部参考_仿真结论.md`。


## 本轮结果（摘要）

| 实验 | 关键读数 |
|---|---|
| LC4-R 任务一 | 全部组学会教师核；双曲 LC 到数值下限 |
| LC4-R 任务二 | E-Rep−E-Plain −4.07e-4（5/5）；H-Rep-LC−H-Plain-LC −1.27e-4（5/5）；H-LR−H-LC −7.4e-4；LC−Common +7.3e-4（对比分支有害） |
| LC5-R | AP：E 族 0.9622–0.9625 > H 族 0.9561–0.9591；H-Rep 与 H-Plain 持平；弱变化召回全组≈0（任务缺陷） |
| LR1 | 对径性质 ρ=r/2 误差 7.4e-15；等距 1.6e-14；互逆 4.6e-14 |
| LR2 | H-Global 响应比随 R 塌缩（0.447→0.082）；H-Local 恒 0.5；共同 Boost 偏差 1.4e-15 |
| LR3 | 展开=折叠 FP64 3.6e-15（全局）/1.4e-14（局部）；FP32 9.5e-7/7.6e-6；负控制全部按预期失败 |
| LR4 | H-Local 响应比恒 0.5；4 邻域融合后降到 ≈0.31（压缩回归）；孤立噪声同等增强 |

完整结论见 `models_RepH/docs/temporary/ILSR/ILSR-LC_v2_修复与局部参考系_仿真结论.md`。
