# BrainOCR-LIF: Brain-Inspired Decision Framework for Robust Character Recognition

> 从强制分类到类脑可信决策：基于原型记忆与漏积分证据积累的残缺字符识别方法

类脑计算课程论文项目。在 clovaai/deep-text-recognition-benchmark 的 CTC-OCR 推理阶段引入四个类脑决策模块，将字符识别从 Top-1 强制分类重构为包含记忆检索、竞争融合、证据积累和不确定性拒识的可信认知决策过程。

## 核心模块

| 模块 | 描述 | 类脑对应 |
|------|------|---------|
| **Prototype Memory** | 分类器权重 → 余弦相似度检索 | 长时记忆 / 内容可寻址存储 |
| **Candidate Competition** | Top-5 三源分数融合重排 (prob + proto + margin) | 侧抑制 / 赢者通吃 (WTA) |
| **LIF Evidence Accumulator** | V_t = 0.7V_{t-1} + e_t 膜电位累积，发放阈值 0.4 | 漏积分发放神经元 |
| **Reject Mechanism** | 三重条件（conf < 0.15 / margin < 0.03 / proto < -0.5） | 元认知监控 |

## 快速开始

```bash
# 安装依赖
pip install torch torchvision pillow numpy matplotlib opencv-python

# 训练 + 脑决策评估（纯数字，2000 迭代）
python quick_demo.py --charset "0123456789" --num_iters 2000 --batch_size 64

# 仅推理（使用已有模型）
python quick_demo.py --charset "0123456789" --skip_train \
  --model_path ./quick_demo_output/best_model.pth --num_demo 8

# 最终对比评估（verify vs correct 模式）
python final_eval.py --num_demo 50

# 生成论文全部图表
python build_paper_assets.py
```

## 实验结果（固定测试集，300 张图像）

| Condition | Baseline Acc | BrainOCR-LIF Acc | Unknown Rate | False Accept |
|-----------|-------------|-----------------|--------------|-------------|
| clean | 100.0% | 100.0% | 0.0% | 0.0% |
| noise_0.3 | 98.0% | 98.0% | 0.0% | 2.0% |
| noise_0.5 | 74.0% | 72.0% | 2.0% | 26.0% |
| blur_0.5 | 0.0% | 0.0% | 10.0% | 90.0% |
| occlusion_0.3 | 14.0% | 22.0% | 6.0% | 72.0% |
| occlusion_0.5 | 8.0% | 14.0% | 4.0% | 82.0% |

## 项目结构

```
├── brain_decision.py          # 核心类脑决策模块
├── model.py                   # 修改：支持中间特征提取
├── quick_demo.py              # 一站式训练+评估
├── demo_brain.py              # Dashboard 演示
├── test_brain.py              # 鲁棒性评估
├── final_eval.py              # 对比评估
├── generate_figures.py        # 论文图生成
├── build_paper_assets.py      # 统一生成全部论文资源
├── paper_assets/              # 论文资源（LaTeX + 10图 + 4表）
└── modules/                   # OCR 模块（修改）
```

## 论文图表

完整论文图表位于 `paper_assets/figures/`，编译后的 PDF 位于 `paper_assets/main_polished.pdf`（20 页）。

```
paper_assets/figures/
├── fig1_ocr_failure_modes.png     # 传统OCR三类失败模式
├── fig2_baseline_ocr_framework.png # 基线CTC-OCR框架
├── fig3_brainocr_lif_framework.png # BrainOCR-LIF总体框架
├── fig4_testset_construction.png   # 合成退化测试集
├── fig5_accuracy_comparison.png    # 准确率对比
├── fig6_unknown_falseaccept.png    # 拒识率与错误接受率
├── fig7_evidence_firingrate.png    # 证据电位与发放率
├── fig8_error_distribution.png     # 错误类型分布
├── fig9_brain_mechanism_mapping.png # 类脑机制映射
└── fig10_lif_schematic.png         # LIF膜电位动态
```

## 背景

本项目基于 [clovaai/deep-text-recognition-benchmark](https://github.com/clovaai/deep-text-recognition-benchmark) (Apache 2.0) 构建。
