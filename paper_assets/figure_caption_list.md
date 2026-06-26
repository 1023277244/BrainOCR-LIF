# BrainOCR-LIF 论文图注列表

---

## 图1: 传统 CTC-OCR 在退化字符识别中的三种失败模式
**文件**: `figures/fig1_ocr_failure_modes.png` / `.pdf`
**位置**: 第1章 引言
**内容**: 三栏结构展示传统 OCR 的三类典型失效：(A) 候选丢弃——残缺字符下 Top-1 错误、Top-2 接近正确，说明贪心解码丢弃候选分布；(B) 强制分类——严重模糊字符下模型仍输出一个确定字符，说明缺少 Unknown 拒识机制；(C) 背景字符幻觉——强噪声背景下 GT=6993 但预测为 27776993，说明背景噪声可能导致插入错误。

## 图2: Baseline CTC-OCR 框架图
**文件**: `figures/fig2_baseline_ocr_framework.png` / `.pdf`
**位置**: 第4章 4.1 基线 CTC-OCR 框架
**内容**: 展示 None-VGG-BiLSTM-CTC 基线模型的四阶段流水线：Input Image → Feature Extraction (VGG) → Sequence Modeling (BiLSTM) → CTC Prediction → Greedy Decode → Output String。

## 图3: BrainOCR-LIF 总体框架图
**文件**: `figures/fig3_brainocr_lif_framework.png` / `.pdf`
**位置**: 第4章 4.2 BrainOCR-LIF 总体框架
**内容**: 展示在 CTC-OCR 基线之上引入的四个类脑决策模块：Prototype Memory → Candidate Competition → LIF Evidence Accumulation → Reject / Accept / Correct Decision。标注四个创新模块及其类脑对应概念。

## 图4: 合成退化测试集构造图
**文件**: `figures/fig4_testset_construction.png` / `.pdf`
**位置**: 第5章 5.1 合成退化测试集构造
**内容**: 六种实验条件下的代表性样本：clean、noise_0.3、noise_0.5、blur_0.5、occlusion_0.3、occlusion_0.5。每张图下方标注条件名称和真实标签。

## 图5: 准确率对比柱状图
**文件**: `figures/fig5_accuracy_comparison.png` / `.pdf`
**位置**: 第6章 6.1–6.4 实验结果与分析
**内容**: 六种条件下 Baseline (CTC Greedy) 与 BrainOCR-LIF 的准确率对比。遮挡条件（occlusion_0.3、occlusion_0.5）标注了提升幅度（+8pp 和 +6pp）。清晰和噪声条件基本保持，模糊条件两者均为 0%。

## 图6: 拒识率与错误接受率图
**文件**: `figures/fig6_unknown_falseaccept.png` / `.pdf`
**位置**: 第6章 6.2–6.4
**内容**: 左子图展示六种条件下的 Unknown Rate，右子图展示 False Accept Rate。blur_0.5 下 Unknown=10%，说明拒识机制在严重模糊时有效触发；occlusion 条件下 Unknown 分别为 6% 和 4%。

## 图7: 证据电位与发放率图
**文件**: `figures/fig7_evidence_firingrate.png` / `.pdf`
**位置**: 第6章 6.5 LIF 证据积累定量分析
**内容**: 左子图展示 Avg Evidence Potential，右子图展示 Decision Firing Rate。两项指标在不同退化条件下呈现差异化响应——不呈单调关系——说明 LIF 模块并非简单复用分类置信度。

## 图8: 错误类型分布图
**文件**: `figures/fig8_error_distribution.png` / `.pdf`
**位置**: 第6章 6.6 错误类型分布
**内容**: 堆积柱状图展示各条件下的输出状态分布：Correct（正确识别）、Unknown（拒识）、False Accept（错误接受）。标注了 occlusion_0.5 下 Insertion Error Rate=45.2%——当前方法的主要失效模式。

## 图9: 类脑机制映射图
**文件**: `figures/fig9_brain_mechanism_mapping.png` / `.pdf`
**位置**: 第3章 课程知识映射
**内容**: BrainOCR-LIF 五个模块与五种生物认知机制的双向对应关系：Feature Extraction↔视觉皮层、Prototype Memory↔长时记忆、Candidate Competition↔侧抑制/WTA、LIF Accumulation↔漏积分发放神经元、Reject Decision↔元认知监控。

## 图10: LIF 膜电位动态示意图
**文件**: `figures/fig10_lif_schematic.png` / `.pdf`
**位置**: 第4章 4.5 漏积分证据积累
**内容**: 展示 LIF 神经元膜电位动态：V_t = 0.7V_{t-1} + evidence_t。包含输入证据脉冲、膜电位曲线、漏电衰减、发放阈值（0.4）以及 firing 点标记。标注了"噪声尖峰衰减"和"持续字符信号累积"两个关键区域。
