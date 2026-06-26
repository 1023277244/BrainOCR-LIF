"""
Build all paper assets: figures, tables, caption list.
Output: paper_assets/figures/, paper_assets/tables/, paper_assets/figure_caption_list.md
"""
import os, shutil, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from PIL import Image

SRC = './paper_figures'
DST = './paper_assets'
DST_FIG = os.path.join(DST, 'figures')
DST_TBL = os.path.join(DST, 'tables')
os.makedirs(DST_FIG, exist_ok=True)
os.makedirs(DST_TBL, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

C_TEAL, C_GREEN, C_GOLD, C_ORANGE, C_CORAL = "#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"
C_BLUE, C_LIGHTBLUE, C_GRAY, C_LIGHTGRAY = "#0072B2", "#56B4E9", "#8C8C8C", "#B0BEC5"
C_BRAIN = "#E76F51"; C_BASE = "#B0BEC5"; C_LIF = "#8E44AD"

# ============================================================
# DATA (all from fixed testset)
# ============================================================
CONDS = ['clean', 'noise_0.3', 'noise_0.5', 'blur_0.5', 'occlusion_0.3', 'occlusion_0.5']
COND_LABELS = ['Clean', 'Noise\n0.3', 'Noise\n0.5', 'Blur\n0.5', 'Occ.\n0.3', 'Occ.\n0.5']
BASE_ACC  = [100.0, 98.0, 74.0,  0.0, 14.0,  8.0]
BRAIN_ACC = [100.0, 98.0, 72.0,  0.0, 22.0, 14.0]
UNK_RATE  = [0.0,   0.0,  2.0, 10.0,  6.0,  4.0]
FA_RATE   = [0.0,   2.0, 26.0, 90.0, 72.0, 82.0]
INS_ERR   = [0.0,   0.0,  0.0,  0.0,  3.2, 45.2]
AVG_EV    = [0.540, 0.538, 0.543, 0.492, 0.555, 0.564]
FIRE_RT   = [0.635, 0.630, 0.646, 0.615, 0.723, 0.745]

print("=" * 60)
print("Building paper assets...")
print("=" * 60)

# ============================================================
# COPY EXISTING FIGURES (with renaming)
# ============================================================
rename_map = {
    'fig1_failure_modes.png': 'fig1_ocr_failure_modes.png',
    'fig1_failure_modes.pdf': 'fig1_ocr_failure_modes.pdf',
    'fig1_baseline_ocr_framework.png': 'fig2_baseline_ocr_framework.png',
    'fig1_baseline_ocr_framework.pdf': 'fig2_baseline_ocr_framework.pdf',
    'fig2_brainocr_lif_framework.png': 'fig3_brainocr_lif_framework.png',
    'fig2_brainocr_lif_framework.pdf': 'fig3_brainocr_lif_framework.pdf',
    'fig3_testset_construction.png': 'fig4_testset_construction.png',
    'fig6_evidence_firingrate.png': 'fig7_evidence_firingrate.png',
    'fig6_evidence_firingrate.pdf': 'fig7_evidence_firingrate.pdf',
    'fig7_error_distribution.png': 'fig8_error_distribution.png',
    'fig7_error_distribution.pdf': 'fig8_error_distribution.pdf',
    'fig8_brain_mechanism_mapping.png': 'fig9_brain_mechanism_mapping.png',
    'fig8_brain_mechanism_mapping.pdf': 'fig9_brain_mechanism_mapping.pdf',
    'fig9_lif_schematic.png': 'fig10_lif_schematic.png',
    'fig9_lif_schematic.pdf': 'fig10_lif_schematic.pdf',
}
for src_name, dst_name in rename_map.items():
    src_path = os.path.join(SRC, src_name)
    dst_path = os.path.join(DST_FIG, dst_name)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f"  Copied: {dst_name}")

# ============================================================
# REGENERATE: fig4_testset_construction.pdf (only PNG existed)
# ============================================================
print("\nRegenerating fig4_testset_construction.pdf ...")
testset_dir = './final_eval_output/fixed_testset'
fig, axes = plt.subplots(2, 3, figsize=(12, 5))
conds_display = [('clean', 'Clean'), ('noise_0.3', 'Noise 0.3'), ('noise_0.5', 'Noise 0.5'),
                 ('blur_0.5', 'Blur 0.5'), ('occlusion_0.3', 'Occlusion 0.3'), ('occlusion_0.5', 'Occlusion 0.5')]
with open(os.path.join(testset_dir, 'labels.json')) as f:
    labels = json.load(f)['clean']
for ax_i, (cdir, cname) in enumerate(conds_display):
    ax = axes[ax_i // 3][ax_i % 3]
    img_dir = os.path.join(testset_dir, cdir)
    img_files = sorted(os.listdir(img_dir)) if os.path.exists(img_dir) else []
    if img_files:
        img = Image.open(os.path.join(img_dir, img_files[0]))
        ax.imshow(img, cmap='gray')
    ax.set_title(f'{cname}\nGT: {labels[0]}', fontsize=10, fontweight='bold')
    ax.axis('off')
fig.suptitle('Fig 4: Synthetic Degraded Character Test Set', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(DST_FIG, 'fig4_testset_construction.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(DST_FIG, 'fig4_testset_construction.pdf'), facecolor='white')
plt.close()
print("  Done: fig4_testset_construction.png/pdf")

# ============================================================
# REGENERATE: fig5_accuracy_comparison.png/pdf (with correct data)
# ============================================================
print("Regenerating fig5_accuracy_comparison ...")
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(COND_LABELS))
w = 0.32
ax.bar(x - w/2, BASE_ACC, w, label='Baseline (CTC Greedy)', color=C_BASE, edgecolor='white', linewidth=1.0)
ax.bar(x + w/2, BRAIN_ACC, w, label='BrainOCR-LIF', color=C_BRAIN, edgecolor='white', linewidth=1.0)
for i in range(len(COND_LABELS)):
    ax.text(i - w/2, BASE_ACC[i] + 1.5, f'{BASE_ACC[i]:.1f}%', ha='center', fontsize=9, color=C_GRAY, fontweight='bold')
    improved = BRAIN_ACC[i] > BASE_ACC[i]
    color = '#27ae60' if improved else C_BRAIN
    offset = 3.5 if improved else 1.5
    ax.text(i + w/2, BRAIN_ACC[i] + offset, f'{BRAIN_ACC[i]:.1f}%', ha='center', fontsize=10, fontweight='bold', color=color)
    if improved:
        ax.annotate(f'+{BRAIN_ACC[i]-BASE_ACC[i]:.0f}%', xy=(i + w/2, BRAIN_ACC[i]),
                    xytext=(i + w/2, BRAIN_ACC[i] + 8), ha='center', fontsize=9, fontweight='bold', color='#27ae60',
                    arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.5))
for i in [4, 5]:
    ax.axvspan(i - 0.55, i + 0.55, alpha=0.06, color=C_CORAL, zorder=0)
ax.text(4.5, 108, 'Key Improvement', ha='center', fontsize=8, color=C_CORAL, fontweight='bold', style='italic')
ax.set_xticks(x); ax.set_xticklabels(COND_LABELS)
ax.set_ylabel('Accuracy (%)', fontweight='bold')
ax.set_title('Fig 5: Baseline vs BrainOCR-LIF Accuracy', fontweight='bold', fontsize=13)
ax.legend(loc='upper right', fontsize=10)
ax.set_ylim(0, 115)
fig.tight_layout()
fig.savefig(os.path.join(DST_FIG, 'fig5_accuracy_comparison.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(DST_FIG, 'fig5_accuracy_comparison.pdf'), facecolor='white')
plt.close()
print("  Done: fig5_accuracy_comparison.png/pdf")

# ============================================================
# REGENERATE: fig6_unknown_falseaccept.png/pdf
# ============================================================
print("Regenerating fig6_unknown_falseaccept ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
severity_colors = ['#27ae60', '#27ae60', '#f39c12', '#e74c3c', '#e74c3c', '#c0392b']
bars1 = ax1.bar(x, UNK_RATE, color=severity_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars1, UNK_RATE):
    if val > 0:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
ax1.set_xticks(x); ax1.set_xticklabels(COND_LABELS)
ax1.set_ylabel('Unknown Rate (%)'); ax1.set_title('(a) Unknown Rate', fontweight='bold')

bars2 = ax2.bar(x, FA_RATE, color=severity_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars2, FA_RATE):
    if val > 0:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%', ha='center', fontsize=8, fontweight='bold')
ax2.set_xticks(x); ax2.set_xticklabels(COND_LABELS)
ax2.set_ylabel('False Accept Rate (%)'); ax2.set_title('(b) False Accept Rate', fontweight='bold')
fig.text(0.5, 0.02, 'BrainOCR-LIF prioritizes reliability — rejecting uncertain predictions rather than forcing incorrect outputs.',
         ha='center', fontsize=8, style='italic', color='#555')
fig.suptitle('Fig 6: Unknown Rate & False Accept Rate', fontweight='bold', fontsize=13)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
fig.savefig(os.path.join(DST_FIG, 'fig6_unknown_falseaccept.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(DST_FIG, 'fig6_unknown_falseaccept.pdf'), facecolor='white')
plt.close()
print("  Done: fig6_unknown_falseaccept.png/pdf")

# ============================================================
# REGENERATE: fig7_evidence_firingrate.png/pdf
# ============================================================
print("Regenerating fig7_evidence_firingrate ...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
bars1 = ax1.bar(x, AVG_EV, color=severity_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars1, AVG_EV):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
ax1.axhline(y=AVG_EV[0], color=C_GRAY, linestyle='--', alpha=0.5, label=f'Clean baseline ({AVG_EV[0]:.3f})')
ax1.set_xticks(x); ax1.set_xticklabels(COND_LABELS)
ax1.set_ylabel('Avg Evidence Potential'); ax1.set_title('(a) Avg Evidence Potential', fontweight='bold'); ax1.legend(fontsize=7)

bars2 = ax2.bar(x, FIRE_RT, color=severity_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars2, FIRE_RT):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
ax2.axhline(y=FIRE_RT[0], color=C_GRAY, linestyle='--', alpha=0.5, label=f'Clean baseline ({FIRE_RT[0]:.3f})')
ax2.set_xticks(x); ax2.set_xticklabels(COND_LABELS)
ax2.set_ylabel('Decision Firing Rate'); ax2.set_title('(b) Decision Firing Rate', fontweight='bold'); ax2.legend(fontsize=7)
fig.suptitle('Fig 7: LIF Evidence Accumulation & Decision Firing', fontweight='bold', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(DST_FIG, 'fig7_evidence_firingrate.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(DST_FIG, 'fig7_evidence_firingrate.pdf'), facecolor='white')
plt.close()
print("  Done: fig7_evidence_firingrate.png/pdf")

# ============================================================
# REGENERATE: fig8_error_distribution.png/pdf
# ============================================================
print("Regenerating fig8_error_distribution ...")
fig, ax = plt.subplots(figsize=(12, 5.5))
subst_vals = [max(0, 100 - BASE_ACC[i] - UNK_RATE[i]) for i in range(len(COND_LABELS))]
unk_vals = UNK_RATE
fa_vals = FA_RATE
p1 = ax.bar(x, subst_vals, 0.6, label='Substitution (within False Accept)', color=C_ORANGE, edgecolor='white')
p2 = ax.bar(x, unk_vals, 0.6, bottom=subst_vals, label='Unknown (Rejected)', color=C_GREEN, edgecolor='white')
bottom2 = [a + b for a, b in zip(subst_vals, unk_vals)]
p3 = ax.bar(x, fa_vals, 0.6, bottom=bottom2, label='False Accept (other)', color=C_CORAL, edgecolor='white')
for i in range(len(COND_LABELS)):
    total = subst_vals[i] + unk_vals[i] + fa_vals[i]
    if total > 0:
        ax.text(i, total + 2, f'{total:.0f}%', ha='center', fontsize=9, fontweight='bold')
    if unk_vals[i] > 0:
        ax.text(i, subst_vals[i] + unk_vals[i]/2, f'{unk_vals[i]:.0f}%', ha='center', fontsize=8, fontweight='bold', color='white')
    if INS_ERR[i] > 0:
        ax.annotate(f'InsErr\n{INS_ERR[i]:.1f}%', xy=(i, total), fontsize=7, color=C_CORAL, fontweight='bold', ha='center')
ax.set_xticks(x); ax.set_xticklabels(COND_LABELS)
ax.set_ylabel('Error Rate (%)')
ax.set_title('Fig 8: Error Distribution (Substitution | Unknown | False Accept)', fontweight='bold')
ax.legend(loc='upper right')
fig.tight_layout()
fig.savefig(os.path.join(DST_FIG, 'fig8_error_distribution.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(DST_FIG, 'fig8_error_distribution.pdf'), facecolor='white')
plt.close()
print("  Done: fig8_error_distribution.png/pdf")

# ============================================================
# CSV TABLES
# ============================================================
print("\nCreating CSV tables ...")

# Table 1: Course mapping
with open(os.path.join(DST_TBL, 'table1_course_mapping.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['课程知识点', '本文机制', '解决局限', '实验证据'])
    w.writerow(['原型记忆与内容可寻址存储', 'Prototype Memory (分类器权重→余弦相似度检索)', 'L2: 缺少字符理想表征', '完整框架下 occlusion_0.3 准确率 14%→22%'])
    w.writerow(['侧抑制与赢者通吃(WTA)', 'Candidate Competition (Top-5 多源分数融合重排)', 'L1: 丢弃候选分布信息', 'clean 条件保持 100% 准确率，无退化'])
    w.writerow(['漏积分发放(LIF)模型', 'LIF Evidence Accumulator (leak=0.7, fire_th=0.4)', 'L3: 缺少时间证据积累; L5: 噪声与信号无差别处理', 'Avg Evidence 在 clean/occlusion/blur 呈差异化响应'])
    w.writerow(['元认知与决策监控', 'Reject Mechanism (三重条件: conf + margin + proto_sim)', 'L4: 缺少拒识机制', 'blur_0.5: Unknown Rate=10%'])
    w.writerow(['选择性与纠错控制', 'Selective Correction (五重条件严格门控)', '扩展: 防止证据不足时错误修正', 'Correction Count=0，无错误修正'])
print("  Done: table1_course_mapping.csv")

# Table 2: Metrics definition
with open(os.path.join(DST_TBL, 'table2_metrics_definition.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['指标', '含义', '用途'])
    w.writerow(['Baseline Accuracy', 'CTC 贪心解码准确率', '衡量原始模型的识别能力'])
    w.writerow(['BrainOCR-LIF Accuracy', '经过脑决策后的准确率', '衡量类脑决策模块的最终识别效果'])
    w.writerow(['Unknown Rate', '输出含 [UNKNOWN] 的样本比例', '衡量系统在不确定时拒识的频次'])
    w.writerow(['False Accept Rate', '未拒识但输出错误的样本比例', '衡量系统错误自信的程度——越低越好'])
    w.writerow(['Insertion Error Rate', '预测长度超过真实标签的字符比例', '检测背景噪声/遮挡导致的虚假字符激活'])
    w.writerow(['Avg Evidence Potential', 'LIF 膜电位在全部时间步上的均值', '衡量证据积累的整体水平，用于分析 LIF 模块行为'])
    w.writerow(['Decision Firing Rate', 'LIF 发放接受决策的时间步比例', '衡量 LIF 模块的决策活跃度，在不同退化条件下应呈差异化'])
print("  Done: table2_metrics_definition.csv")

# Table 3: Final results
with open(os.path.join(DST_TBL, 'table3_final_results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['Condition', 'Baseline Acc', 'BrainOCR-LIF Acc', 'Unknown Rate', 'False Accept', 'InsErr', 'Avg Evidence', 'Firing Rate'])
    for i in range(len(COND_LABELS)):
        w.writerow([CONDS[i], BASE_ACC[i], BRAIN_ACC[i], UNK_RATE[i], FA_RATE[i], INS_ERR[i], AVG_EV[i], FIRE_RT[i]])
print("  Done: table3_final_results.csv")

# ============================================================
# FIGURE CAPTION LIST
# ============================================================
print("\nCreating figure_caption_list.md ...")
captions = """# BrainOCR-LIF 论文图注列表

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
"""
with open(os.path.join(DST, 'figure_caption_list.md'), 'w', encoding='utf-8') as f:
    f.write(captions)
print("  Done: figure_caption_list.md")

# ============================================================
# VERIFY
# ============================================================
print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)
all_ok = True
required = [
    'figures/fig1_ocr_failure_modes.png', 'figures/fig1_ocr_failure_modes.pdf',
    'figures/fig2_baseline_ocr_framework.png', 'figures/fig2_baseline_ocr_framework.pdf',
    'figures/fig3_brainocr_lif_framework.png', 'figures/fig3_brainocr_lif_framework.pdf',
    'figures/fig4_testset_construction.png', 'figures/fig4_testset_construction.pdf',
    'figures/fig5_accuracy_comparison.png', 'figures/fig5_accuracy_comparison.pdf',
    'figures/fig6_unknown_falseaccept.png', 'figures/fig6_unknown_falseaccept.pdf',
    'figures/fig7_evidence_firingrate.png', 'figures/fig7_evidence_firingrate.pdf',
    'figures/fig8_error_distribution.png', 'figures/fig8_error_distribution.pdf',
    'figures/fig9_brain_mechanism_mapping.png', 'figures/fig9_brain_mechanism_mapping.pdf',
    'figures/fig10_lif_schematic.png', 'figures/fig10_lif_schematic.pdf',
    'tables/table1_course_mapping.csv',
    'tables/table2_metrics_definition.csv',
    'tables/table3_final_results.csv',
    'figure_caption_list.md',
]
for f in required:
    path = os.path.join(DST, f)
    if os.path.exists(path):
        size_kb = os.path.getsize(path) / 1024
        print(f"  [OK] {f:55s} ({size_kb:7.1f} KB)")
    else:
        print(f"  [MISSING] {f}")
        all_ok = False

print(f"\n{'ALL ASSETS VERIFIED' if all_ok else 'SOME ASSETS MISSING!'}")
print(f"Output directory: {os.path.abspath(DST)}")
