# RepVGG 参考代码说明

- 位置：`models_RepH/RepVGG/`
- 来源：https://github.com/DingXiaoH/RepVGG
- 克隆方式：`git clone https://github.com/DingXiaoH/RepVGG.git .`（目录内直接克隆，保留 `.git`）
- 克隆日期：2026-12-09
- HEAD commit：`eae7c5204001eaf195bbe2ee72fb6a37855cce33`（2023-02-10，Update README.md）

## 阅读入口（对应《调研文献记录和方向.md》第五节）

| 文件 | 作用 |
|------|------|
| `repvgg.py` | 训练期多分支模块（`RepVGGBlock`）、`get_equivalent_kernel_bias()`、`switch_to_deploy()`、`repvgg_model_convert()` |
| `utils.py` | 转换与辅助函数（含 `fuse_bn`、`fuse_conv_bn` 等） |
| `main.py` | ImageNet 训练/评估入口 |
| `tools/verify.py` | 转换前后输出一致性验证脚本 |
| `tools/convert.py`、`tools/insert_bn.py` | 权重转换与 BN 插入工具 |
| `repvggplus.py`、`repvggplus_custom_L2.py` | 后续 RepVGGplus 实现，**复现 CVPR 2021 原论文时不要混用** |

## 注意

- 这是原仓库的完整工作树（data/、train/、quantization/、tools/ 均在），不是裁剪版。
- 该目录自带 `.git`，属于独立仓库；本项目的 `git status` 不会跟踪其内部文件，`models_RepH/RepVGG/` 在父仓库中会表现为未跟踪目录（或空目录）。
- 若要作为本项目源码纳入版本管理，需先删除其 `.git` 或改为 submodule；当前按“参考代码”保留原样。
