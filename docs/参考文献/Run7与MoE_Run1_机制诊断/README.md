# Run7 与 MoE Run1：原型内容、几何归因和路由贡献

核实日期：2026-10-30。研究对象为普通 RGB、全监督二值变化检测，保持完整 Q，仅压缩 KV。本文将文献结论与 CASA 的待验证方案分别表述；实际运行结果见两份[Run7 分析](../../temporary/CASA_Pyramid_Run7_深度分析_调研与改进方案.md)和[MoE Run1 分析](../../temporary/CASA_MoE_四专家架构设计_调研与验证方案.md)。

## 采用的文献

| 文献 | 正式出处 | 官方全文与代码 | 解决的问题 |
|---|---|---|---|
| Yun Yue, Fangzhou Lin, Guanyi Mou, Ziming Zhang. **Understanding Hyperbolic Metric Learning Through Hard Negative Sampling**（HypMix） | WACV 2024 | [CVF PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Yue_Understanding_Hyperbolic_Metric_Learning_Through_Hard_Negative_Sampling_WACV_2024_paper.pdf)；[作者全文](https://arxiv.org/html/2404.15523v2)；[官方代码](https://github.com/YunYunY/HypMix) | 双曲/欧氏比较中的温度混淆，以及两种几何是否存在有用互补 |
| Jieru Mei, Liang-Chieh Chen, Alan Yuille, Cihang Xie. **SPFormer: Enhancing Vision Transformer with Superpixel Representation** | TMLR，2025 年 1 月；作者预印本为 2024 年 | [正式论文](https://openreview.net/pdf?id=nu1SjVgSuy)；[作者开放 PDF](https://arxiv.org/pdf/2401.02931)；[作者团队发表记录](https://ucsc-vlaa.github.io/publications.html) | 压缩单元与语义边界不一致，粗特征无法代表局部内容 |
| Zhongyang Li, Ziyue Li, Tianyi Zhou. **R2-T2: Re-Routing in Test-Time for Multimodal Mixture-of-Experts** | ICML 2025，PMLR 267:35292–35316 | [PMLR](https://proceedings.mlr.press/v267/li25bc.html)；[正式 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25bc/li25bc.pdf)；[官方仓库](https://github.com/tianyi-lab/R2-T2) | 专家能力与路由器选择能力需要分开判断 |
| Anzhe Cheng et al. **ERMoE: Eigen-Reparameterized Mixture-of-Experts for Stable Routing and Interpretable Specialization** | CVPR 2026，12997–13006 | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_ERMoE_Eigen-Reparameterized_Mixture-of-Experts_for_Stable_Routing_and_Interpretable_Specialization_CVPR_2026_paper.html)；[正式 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Cheng_ERMoE_Eigen-Reparameterized_Mixture-of-Experts_for_Stable_Routing_and_Interpretable_Specialization_CVPR_2026_paper.pdf)；[作者全文 v2](https://arxiv.org/html/2511.10971v2)；[官方代码](https://github.com/Belis0811/ERMoE) | 路由与专家表征对应关系；作为相关工作及实现边界参考 |

SPFormer 的正式出处为 TMLR 2025；本次未确认作者公开的官方实现。HypMix 官方仓库采用 MIT；ERMoE 官方仓库采用 AGPL-3.0，默认分支为 `master`。R2-T2 仓库采用 MIT，本次采用其论文中的诊断思想。

## 本地材料

原型与路由诊断的四份作者开放全文：[HypMix v2](HypMix(WACV2024,arXiv版).pdf)、[SPFormer](SPFormer(TMLR2025,arXiv版).pdf)、[R2-T2](R2-T2(ICML2025,arXiv版).pdf)、[ERMoE v2](ERMoE(CVPR2026,arXiv版).pdf)。作者版与正式会议/期刊出处分别记录，不把预印本提交年份当作发表年份。

精简参考代码为[HypMix](../../../others/HypMix/README.md)、[ERMoE](../../../others/ERMoE/README.md)、[MoCE-IR](../../../others/MoCE-IR/README.md)和[STViT](../../../others/STViT/README.md)。各目录保留核心函数与来源；前三者保留上游许可声明，STViT 明确记录未确认许可证，不由CASA训练路径导入。SPFormer只作为论文依据；R2-T2只采用路由干预的研究思路。

## 1. 几何收益必须与温度和内容分离

HypMix 分析了视觉对比学习中距离、温度和困难负样本权重的关系，并观察到适当调温后的欧氏模型也有竞争力。其混合几何方法说明互补是可以研究的现象，但没有保证任意两种几何融合都优于单空间。[论文 §3–4](https://arxiv.org/html/2404.15523v2)

对 CASA 的直接启发是：注意力排序、softmax 尖锐程度、写回幅度应分别比较。Run7 的半径非零且有变化只能排除部分退化；它不能证明存在与二值任务相关的层级。H/E 若使用不同投影、辅助项或门控，也不能将差值全部归给距离。

**最小实验建议。** 固定 KV 内容、Q/K 维度、门控、辅助监督、初始化和训练预算，比较 Lorentz 与平方欧氏距离；两者保留相同数量的可学习温度参数。先在同一验证样本记录距离分布、注意力熵、检索排序和真正纠错的像素，再用匹配重训评价最终效果。温度初始化只用 train/val 做少量对照，不在 test 搜索。若排序与纠错高度相同，仅熵不同，应先解释为检索强度差异；若相同温度自由度下 H 仍稳定修复 E 的错误，才继续研究几何互补。

## 2. 压缩质量取决于内容归属，不只取决于 token 数

SPFormer 用局部像素—超像素交叉注意力更新代表及其关联，允许相邻区域竞争，以维护高分辨率内容和较少代表之间的对应关系。其算法同时处理像素与超像素两条表示流。[作者全文 §3](https://arxiv.org/html/2401.02931v1)

CASA 可采用的研究问题是“固定格内两个类别原型是否混入互不相容的内容”，而不是直接替换骨干。类别检索的 log-odds 正确，不等于被检索 V 对当前像素有用；类别均值还可能把小建筑、边界和背景纹理压在一起。

**最小实验建议。** 在 train/val 上测量各格内分配到变化原型的真实变化占比、同类特征离散程度，以及这些量与全局分支新增 FP/FN 的对应。若低纯度区域确实产生更多错误，才在相同 224 KV 预算下加入一次区域内内容重加权：以当前代表和像素的 cosine 修正类别分配权重，Q 位置全部保留，K/V 继续同源。该最小候选不改变区域归属，区别于 SPFormer 的邻域代表竞争；只有区域内更新不足且边界归属证据明确时，再研究后者。固定一次更新便于测量成本和归因。若原型更纯而预测不改善，应回到写回/解码器作用研究，不继续增加聚类迭代。

这项方案是从 SPFormer 得到的 CASA 假设，不是原论文已经验证的变化检测方法。原文分类或语义分割成绩不能作为 CASA 的预期涨幅。

## 3. 先判断路由有没有选对，再判断专家是否不足

R2-T2 在多模态模型中调整路由权重，展示了专家不变时路由仍可能存在改进空间；其方法使用邻近参考样本指导重路由。[正式论文](https://proceedings.mlr.press/v267/li25bc.html)

CASA 的首要借鉴是因果诊断：相同专家在固定权重、动态权重、置换权重下有什么区别。MoE 与等权模型分别训练得到的差值还包含优化轨迹差异；路由图看起来有结构、总体熵较高，也不能证明动态选择改善了最终分割。

**最小实验建议。** 在冻结的 MoE checkpoint 上，使用预先固定的验证集比较原路由、逐尺度验证均值路由、图内空间置换路由和逐个专家修正置零。均值路由应由另一个固定校准子集估计，避免用同一评估子集拟合常量后直接报告优势。按变化/未变、边界/内部统计分割损失、FP/FN 与 F1。若动态路由不能胜过常量路由，优先简化路由或检查专家幅值；若仅某专家移除会稳定恶化，先保留该专家验证双路方案。完整重训消融用于检验替代后的适应能力，不能被冻结干预替代。

本项目采用 train/val 机制分析；R2-T2 的测试时自适应流程不进入当前正式评价协议。

## 4. ERMoE 的借鉴范围

ERMoE 把路由与专家表征联系起来，论文使用专家基及上下文匹配打分。这支持检查“路由器是否能识别哪个专家适合当前内容”这一问题。[作者论文](https://arxiv.org/html/2511.10971v2)

其当前公开 `ERMoE.py` 的 `route()` 会先对全部 ViT 专家执行 `_encode()`，之后再选择 Top-k；`_diag_energy_score()` 使用投影后注意力矩阵的对角能量占比。[官方源码](https://github.com/Belis0811/ERMoE/blob/master/ERMoE.py) 因而该文件可用于理解一种表征相关评分，不能直接作为 CASA 减少专家执行次数的实现模板。

CASA 下一步更适合先用已有专家输出的分歧、幅值和冻结消融检验路由，尚无依据引入特征分解或大规模正交参数化。

## 5. 与已有参考的关系

| 已有材料 | 本轮继续使用的结论 | 对应动作 |
|---|---|---|
| [FreqFusion，TPAMI 2024](../Run4_压缩与双曲检索/README.md)；[作者代码与特征分析](https://github.com/Linwei-Chen/FreqFusion/tree/main/feat_tool) | 区域内一致性和边界定位是两个不同问题 | 同时观察内部、边界、FP/FN；不以高频能量上升代替分割收益 |
| [WTConv，ECCV 2024](../MoE动态专家探索/README.md) | 小波分解/重建提供频率处理结构依据 | 区分低频结构、高频细节与位移干扰；不把所有高频当成真实变化 |
| [Routers in Vision MoE，TMLR 2024](../MoE动态专家探索/README.md) | 路由选择要连同计算预算评价 | 记录完整 predict 延迟；均匀专家占比不作为单独优化目标 |
| [SARE-CD，Remote Sensing 2026](../MoE动态专家探索/README.md) | 变化检测已有异构专家及像素软路由 | 贡献应落在具体证据互补与收益/成本，不能只宣称首次引入异构专家 |
| [Hypformer、数值稳定性与 Visual Hierarchies](../文献索引.md) | 几何实现、数值范围和任务语义需要分别验证 | 有限距离与非零梯度是实现健康证据；层级和精度优势另需证据 |

## 补充：两份研究方案的直接依据

这五份全文与上表四篇共同组成九篇归档。HyperProtoSeg 为 CVF 正式全文，其余为作者 arXiv 版本；Geometry Audit 仍为预印本。

| 本地全文 | 题名 | 出处 | 官方来源与用途 |
|---|---|---|---|
| [HyperProtoSeg](HyperProtoSeg(CVPR2026).pdf) | Hyperbolic Prototype Learning with Uncertainty-Aware Consistency for Continual Test-Time Segmentation | CVPR 2026，34694–34703 | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Gole_Hyperbolic_Prototype_Learning_with_Uncertainty-Aware_Consistency_for_Continual_Test-Time_Segmentation_CVPR_2026_paper.html)；原型几何与任务读出，区别于全监督二值 CD |
| [Geometry Audit](Geometry-Operating-Point-Audit(arXiv2026v3).pdf) | Is the Geometry Doing the Work? An Operating-Point Audit of Hierarchy in Hyperbolic Vision–Language Models | arXiv:2607.05268v3，2026；预印本 | [作者 v3](https://arxiv.org/abs/2607.05268v3)；运行点、角度/径向干预，不将其 VLM 退化结论套用 CASA |
| [ProtoSeg](ProtoSeg(CVPR2022,arXiv版).pdf) | Rethinking Semantic Segmentation: A Prototype View | CVPR 2022，2582–2593；基础方法 | [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Rethinking_Semantic_Segmentation_A_Prototype_View_CVPR_2022_paper.html) / [官方代码](https://github.com/tfzhou/ProtoSeg)；一类多个内容代表，与逐图区域池化区别 |
| [MoCE-IR](MoCE-IR(CVPR2025,arXiv版).pdf) | Complexity Experts are Task-Discriminative Learners for Any Image Restoration | CVPR 2025，12753–12763 | [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Zamfir_Complexity_Experts_are_Task-Discriminative_Learners_for_Any_Image_Restoration_CVPR_2025_paper.html) / [官方代码](https://github.com/eduardzamfir/MoCE-IR)；异构复杂度专家和图像级路由，不直接迁移为像素 CD |
| [Default MoE](Default-MoE(NeurIPS2025,arXiv版).pdf) | Dense Backpropagation Improves Training for Sparse Mixture-of-Experts | NeurIPS 2025 主会 | [会议](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f69707de866eb0805683d3521756b73f-Abstract-Conference.html) / [作者版](https://arxiv.org/abs/2504.12463)；稀疏 router 梯度问题，Run1 dense 软混合不直接适用 |

**几何与任务读出。** HyperProtoSeg 的 Poincaré 类原型、可靠核心/不确定边界及持续测试时适应是一整套设定；CASA 只能借此强调原型与像素任务读出的联系，不移植其适应流程。Geometry Audit 对七个 VLM checkpoint 的运行点及匹配干预说明，仅验证非零半径不足以认定层级有效；其近欧式结论不是 Run7 的结论。ProtoSeg 用非参数、多原型表示类内模式，支持检查均值压缩损失，但不证明 CASA 的两个区域子原型已经覆盖多模态。

**异构专家与路由训练。** MoCE-IR 以不同复杂度专家研究图像恢复任务分配。保留的官方 RoutingFunction 结合全局特征与频率嵌入、noisy Top-k 以及复杂度加权 importance/load loss。固定源码版本的 eval 仍采样噪声；原 AdapterLayer 的 eval 分派带 batch=1 假定。因此参考其信号设计，不整体移植推理路径。

Default MoE 以专家输出 EMA 近似缺失激活，补充稀疏模型 router 梯度。Run1 全部专家稠密计算、已有非零梯度，它的失效尚不能归为稀疏路由反向信息缺失。现阶段不增加默认向量、均衡项或强制正交。

**作者与版本。** HyperProtoSeg：Siddhant Gole、Akash Pal、Amit More、S Divakar Bhat、Subhasis Chaudhuri、Biplab Banerjee；Geometry Audit：Jaeyoung Kim、Eunseok Kim、Dongsuk Jang，v3，2026-07-16；ProtoSeg：Tianfei Zhou、Wenguan Wang、Ender Konukoglu、Luc Van Gool；MoCE-IR：Eduard Zamfir、Zongwei Wu、Nancy Mehta、Yuedong Tan、Danda Pani Paudel、Yulun Zhang、Radu Timofte；Default MoE：Ashwinee Panda、Vatsal Baherwani、Zain Sarwar、Benjamin Thérien、Sambit Sahu、Tom Goldstein、Supriyo Chakraborty。正式 venue 以表中会议页面为准，arXiv 首次提交年份不替代发表年份。

## 局限

此处为围绕实际问题的定向调研，不是穷尽式文献综述。SPFormer 方法阅读依据作者开放版本，正式 venue 已由 TMLR 论文首页及作者发表记录核实；未找到可确认的官方代码。ERMoE 方法阅读依据作者 v2，公开代码的计算路径与论文表述分别记录。所有跨任务文献仅提供机制依据，不为 CASA 预报精度提升；正式论文对照仍需匹配数据划分、选模规则、训练预算及效率测量条件。
