"""
Generate all paper figures for BrainOCR-LIF.
Output: ./paper_figures/ directory with 8 publication-quality figures.

Figures:
  1. fig1_baseline_ocr_framework.png
  2. fig2_brainocr_lif_framework.png
  3. fig3_testset_construction.png
  4. fig4_accuracy_comparison.png
  5. fig5_unknown_falseaccept.png
  6. fig6_evidence_firingrate.png
  7. fig7_error_distribution.png
  8. fig8_brain_mechanism_mapping.png
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
from matplotlib.gridspec import GridSpec
from PIL import Image

OUTPUT_DIR = './paper_figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# Publication Styling
# ==============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.12,
    "grid.linestyle": "-",
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
})

# Ocean Dusk palette
C_TEAL = "#264653"
C_GREEN = "#2A9D8F"
C_GOLD = "#E9C46A"
C_ORANGE = "#F4A261"
C_CORAL = "#E76F51"
C_BLUE = "#0072B2"
C_LIGHTBLUE = "#56B4E9"
C_GRAY = "#8C8C8C"
C_LIGHTGRAY = "#B0BEC5"
C_BRAIN = "#E76F51"   # BrainOCR color (coral, stands out)
C_BASE = "#B0BEC5"     # Baseline color (gray, recedes)
C_LIF = "#8E44AD"       # LIF color (purple)

FIG_SINGLE = (6.5, 4.5)
FIG_FULL = (10, 5)
FIG_DOUBLE = (12, 5.5)

# Data
CONDITIONS = ['Clean', 'Noise\n0.3', 'Noise\n0.5', 'Blur\n0.5', 'Occ.\n0.3', 'Occ.\n0.5']
COND_SHORT = ['Clean', 'Noise_0.3', 'Noise_0.5', 'Blur_0.5', 'Occ_0.3', 'Occ_0.5']
BASE_ACC = [100.0, 98.0, 74.0, 0.0, 14.0, 8.0]
BRAIN_ACC = [100.0, 98.0, 72.0, 0.0, 22.0, 14.0]
UNK_RATE = [0.0, 0.0, 2.0, 10.0, 6.0, 4.0]
FA_RATE = [0.0, 2.0, 26.0, 90.0, 72.0, 82.0]
AVG_EVIDENCE = [0.540, 0.538, 0.543, 0.492, 0.555, 0.564]
FIRING_RATE = [0.635, 0.630, 0.646, 0.615, 0.723, 0.745]


# ==============================================================================
# Fig 1: Baseline OCR Framework
# ==============================================================================
def fig1_baseline_framework():
    print("Generating Fig 1: Baseline OCR Framework...")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    boxes = [
        (1, 3, 1.6, 1.0, 'Input\nImage', C_LIGHTGRAY),
        (3.2, 3, 1.6, 1.0, 'Feature\nExtraction\n(VGG)', C_TEAL),
        (5.4, 3, 1.6, 1.0, 'Sequence\nModeling\n(BiLSTM)', C_GREEN),
        (7.6, 3, 1.6, 1.0, 'CTC\nPrediction', C_GOLD),
    ]
    for x, y, w, h, label, color in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                              facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')

    # Arrows
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        y1 = boxes[i][1] + boxes[i][3]/2
        x2 = boxes[i+1][0]
        ax.annotate('', xy=(x2, y1), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=2.5))

    # Output
    ax.text(9.6, 3.5, 'Output\nString', ha='center', fontsize=11, fontweight='bold', color=C_CORAL)

    ax.set_title('Fig 1: Baseline CTC-OCR Model Architecture', fontsize=14, fontweight='bold', pad=15)
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_baseline_ocr_framework.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_baseline_ocr_framework.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig1_baseline_ocr_framework.png/pdf")


# ==============================================================================
# Fig 2: BrainOCR-LIF Framework
# ==============================================================================
def fig2_brainocr_framework():
    print("Generating Fig 2: BrainOCR-LIF Framework...")
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Title
    ax.text(6, 7.7, 'BrainOCR-LIF: Brain-Inspired Decision Framework',
            ha='center', fontsize=15, fontweight='bold', color=C_TEAL)

    # Row 1: Baseline
    ax.text(6, 7.1, 'Baseline OCR Pipeline', ha='center', fontsize=10,
            fontweight='bold', color=C_GRAY, style='italic')
    baseline_boxes = [
        (1.2, 5.8, 1.4, 0.8, 'Input\nImage', C_LIGHTGRAY),
        (3.2, 5.8, 1.4, 0.8, 'Feature\nExtract', C_TEAL),
        (5.2, 5.8, 1.4, 0.8, 'Seq\nModel', C_GREEN),
        (7.2, 5.8, 1.4, 0.8, 'CTC\nDecode', C_GOLD),
        (9.2, 5.8, 1.4, 0.8, 'Baseline\nOutput', C_LIGHTGRAY),
    ]
    for x, y, w, h, label, color in baseline_boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='white', linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=8, fontweight='bold', color='white')
    for i in range(len(baseline_boxes) - 1):
        ax.annotate('', xy=(baseline_boxes[i+1][0], baseline_boxes[i+1][1]+0.4),
                    xytext=(baseline_boxes[i][0]+baseline_boxes[i][2], baseline_boxes[i][1]+0.4),
                    arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=1.5))

    # Divider
    ax.axhline(y=5.2, xmin=0.05, xmax=0.95, color=C_GRAY, lw=1, linestyle='--', alpha=0.5)
    ax.text(11.5, 5.1, 'Brain-Inspired\nDecision Layer', ha='center', fontsize=9,
            fontweight='bold', color=C_CORAL, style='italic')

    # Row 2: Brain Decision Modules
    module_y = 3.2
    module_h = 1.2
    modules = [
        (0.8, module_y, 1.8, module_h, 'Prototype\nMemory\n(Classifier Weights)', C_CORAL, 'Innovation 1'),
        (3.0, module_y, 1.8, module_h, 'Candidate\nCompetition\n(Top-k Fusion)', C_ORANGE, 'Innovation 2'),
        (5.2, module_y, 1.8, module_h, 'LIF Evidence\nAccumulation\n(V_t=leak*V_{t-1}+E)', C_LIF, 'Innovation 3'),
        (7.4, module_y, 1.8, module_h, 'Reject\nMechanism\n(3-Condition)', C_BLUE, 'Innovation 4'),
        (9.5, module_y, 1.8, module_h, 'Selective\nCorrection\n(Evidence>Thresh)', C_GREEN, ''),
    ]
    for x, y, w, h, label, color, badge in modules:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                              facecolor=color, edgecolor='white', linewidth=2, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=8, fontweight='bold', color='white')
        if badge:
            ax.text(x + w/2, y + h + 0.15, badge, ha='center', fontsize=7,
                    fontweight='bold', color=color, style='italic')

    # Arrows between modules
    for i in range(len(modules) - 1):
        x1 = modules[i][0] + modules[i][2]
        y1 = modules[i][1] + modules[i][3]/2
        x2 = modules[i+1][0]
        ax.annotate('', xy=(x2, y1), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=2))

    # Row 3: Decision outputs
    out_y = 1.4
    outputs = [
        (2.5, out_y, 2.0, 0.7, 'ACCEPT\n(keep baseline)', C_GREEN),
        (5.5, out_y, 2.0, 0.7, 'REJECT\n(output [?])', C_CORAL),
        (8.5, out_y, 2.0, 0.7, 'CORRECT\n(strong evidence)', C_GOLD),
    ]
    for x, y, w, h, label, color in outputs:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='white', linewidth=1.5, alpha=0.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')

    # Connect last module to outputs
    ax.annotate('', xy=(3.5, out_y + 0.7), xytext=(8.3, module_y),
                arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=2, connectionstyle="arc3,rad=0.3"))

    # Vertical flow from baseline
    ax.annotate('', xy=(6, 5.2), xytext=(6, module_y + module_h),
                arrowprops=dict(arrowstyle='->', color=C_CORAL, lw=2.5))

    ax.set_title('Fig 2: BrainOCR-LIF Overall Framework', fontsize=14, fontweight='bold', pad=10)
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig2_brainocr_lif_framework.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig2_brainocr_lif_framework.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig2_brainocr_lif_framework.png/pdf")


# ==============================================================================
# Fig 3: Test Set Construction (use actual images from fixed_testset)
# ==============================================================================
def fig3_testset_construction():
    print("Generating Fig 3: Test Set Construction...")
    testset_dir = './final_eval_output/fixed_testset'
    fig, axes = plt.subplots(2, 3, figsize=(12, 5))
    conditions = [
        ('clean', 'Clean'),
        ('noise_0.3', 'Noise 0.3'),
        ('noise_0.5', 'Noise 0.5'),
        ('blur_0.5', 'Blur 0.5'),
        ('occlusion_0.3', 'Occlusion 0.3'),
        ('occlusion_0.5', 'Occlusion 0.5'),
    ]
    # Load labels
    with open(os.path.join(testset_dir, 'labels.json')) as f:
        labels = json.load(f)['clean']

    for ax_i, (cond_dir, cond_name) in enumerate(conditions):
        ax = axes[ax_i // 3][ax_i % 3]
        img_dir = os.path.join(testset_dir, cond_dir)
        if os.path.exists(img_dir):
            img_files = sorted(os.listdir(img_dir))
            if img_files:
                img = Image.open(os.path.join(img_dir, img_files[0]))
                ax.imshow(img, cmap='gray')
        gt = labels[0] if labels else '???'
        ax.set_title(f'{cond_name}\nGT: {gt}', fontsize=10, fontweight='bold')
        ax.axis('off')

    fig.suptitle('Fig 3: Synthetic Degraded Character Test Set Construction',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig3_testset_construction.png'), facecolor='white')
    plt.close()
    print("  Saved fig3_testset_construction.png")


# ==============================================================================
# Fig 4: Accuracy Comparison Bar Chart
# ==============================================================================
def fig4_accuracy_comparison():
    print("Generating Fig 4: Accuracy Comparison...")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(CONDITIONS))
    w = 0.32

    bars1 = ax.bar(x - w/2, BASE_ACC, w, label='Baseline (CTC Greedy)',
                   color=C_BASE, edgecolor='white', linewidth=1.0, zorder=2)
    bars2 = ax.bar(x + w/2, BRAIN_ACC, w, label='BrainOCR-LIF',
                   color=C_BRAIN, edgecolor='white', linewidth=1.0, zorder=2)

    # Annotate ALL bars with values
    for bar, val in zip(bars1, BASE_ACC):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color=C_GRAY, fontweight='bold')
    for bar, val in zip(bars2, BRAIN_ACC):
        # Highlight improvements in occlusion
        i = list(bars2).index(bar)
        improved = val > BASE_ACC[i]
        color = '#27ae60' if improved else C_BRAIN
        offset = 3.5 if improved else 1.5
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10,
                fontweight='bold', color=color)
        if improved:
            delta = val - BASE_ACC[i]
            ax.annotate(f'+{delta:.0f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(bar.get_x() + bar.get_width()/2, bar.get_height() + 8),
                        ha='center', fontsize=9, fontweight='bold', color='#27ae60',
                        arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.5))

    # Highlight occlusion region
    for i in [4, 5]:
        ax.axvspan(i - 0.55, i + 0.55, alpha=0.06, color=C_CORAL, zorder=0)
    ax.text(4.5, 108, 'Key Improvement\nRegion', ha='center', fontsize=8,
            color=C_CORAL, fontweight='bold', style='italic')

    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS)
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Fig 4: Baseline vs BrainOCR-LIF Accuracy Across Degradation Conditions',
                 fontweight='bold', fontsize=13)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0, 115)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig4_accuracy_comparison.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig4_accuracy_comparison.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig4_accuracy_comparison.png/pdf")


# ==============================================================================
# Fig 5: Unknown Rate + False Accept Rate
# ==============================================================================
def fig5_unknown_falseaccept():
    print("Generating Fig 5: Unknown Rate & False Accept Rate...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_DOUBLE)
    x = np.arange(len(CONDITIONS))

    # (a) Unknown Rate
    bars = ax1.bar(x, UNK_RATE, color=[C_GREEN if v == 0 else C_CORAL if v > 5 else C_ORANGE for v in UNK_RATE],
                   edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, UNK_RATE):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(COND_SHORT, rotation=30, ha='right', fontsize=8)
    ax1.set_ylabel('Unknown Rate (%)')
    ax1.set_title('(a) Unknown Rate', fontweight='bold')

    # (b) False Accept Rate
    bars = ax2.bar(x, FA_RATE, color=[C_GREEN if v == 0 else C_CORAL for v in FA_RATE],
                   edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, FA_RATE):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', fontsize=8, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(COND_SHORT, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel('False Accept Rate (%)')
    ax2.set_title('(b) False Accept Rate', fontweight='bold')

    # Annotation explaining the reliability philosophy
    fig.text(0.5, 0.02,
             'Note: BrainOCR-LIF prioritizes reliability over raw accuracy — rejecting uncertain predictions rather than forcing incorrect outputs.',
             ha='center', fontsize=8, style='italic', color='#555')

    fig.suptitle('Fig 5: BrainOCR-LIF Unknown Rate & False Accept Rate — Reliability Metrics',
                 fontweight='bold', fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig5_unknown_falseaccept.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig5_unknown_falseaccept.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig5_unknown_falseaccept.png/pdf")


# ==============================================================================
# Fig 6: Avg Evidence + Firing Rate
# ==============================================================================
def fig6_evidence_firingrate():
    print("Generating Fig 6: Evidence & Firing Rate...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_DOUBLE)
    x = np.arange(len(CONDITIONS))

    severity_colors = ['#27ae60', '#27ae60', '#f39c12', '#e74c3c', '#e74c3c', '#c0392b']
    # (a) Avg Evidence
    bars = ax1.bar(x, AVG_EVIDENCE, color=severity_colors, edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, AVG_EVIDENCE):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax1.axhline(y=AVG_EVIDENCE[0], color=C_GRAY, linestyle='--', alpha=0.5, label=f'Clean baseline ({AVG_EVIDENCE[0]:.3f})')
    ax1.set_xticks(x)
    ax1.set_xticklabels(COND_SHORT, rotation=30, ha='right', fontsize=8)
    ax1.set_ylabel('Average Evidence Potential')
    ax1.set_title('(a) Avg Evidence Potential', fontweight='bold')
    ax1.legend(fontsize=7)

    # (b) Firing Rate
    bars = ax2.bar(x, FIRING_RATE, color=severity_colors, edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, FIRING_RATE):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax2.axhline(y=FIRING_RATE[0], color=C_GRAY, linestyle='--', alpha=0.5, label=f'Clean baseline ({FIRING_RATE[0]:.3f})')
    ax2.set_xticks(x)
    ax2.set_xticklabels(COND_SHORT, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel('Decision Firing Rate')
    ax2.set_title('(b) Decision Firing Rate', fontweight='bold')
    ax2.legend(fontsize=7)

    fig.suptitle('Fig 6: LIF Evidence Accumulation & Decision Firing Across Conditions',
                 fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig6_evidence_firingrate.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig6_evidence_firingrate.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig6_evidence_firingrate.png/pdf")


# ==============================================================================
# Fig 7: Error Distribution
# ==============================================================================
def fig7_error_distribution():
    print("Generating Fig 7: Error Distribution...")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(COND_SHORT))
    w = 0.6

    subst_vals = []
    unk_vals = []
    fa_vals = []
    for i in range(len(COND_SHORT)):
        base_err = max(0, 100 - BASE_ACC[i])
        unk = UNK_RATE[i]
        fa = FA_RATE[i]
        subst = max(0, base_err - unk - fa)
        subst_vals.append(subst)
        unk_vals.append(unk)
        fa_vals.append(fa)

    # Stacked bar: Substitution (bottom) + Unknown + False Accept
    p1 = ax.bar(x, subst_vals, w, label='Substitution Error', color=C_ORANGE, edgecolor='white')
    p2 = ax.bar(x, unk_vals, w, bottom=subst_vals, label='Rejected (Unknown)', color=C_GREEN, edgecolor='white')
    bottom2 = [a + b for a, b in zip(subst_vals, unk_vals)]
    p3 = ax.bar(x, fa_vals, w, bottom=bottom2, label='False Accept', color=C_CORAL, edgecolor='white')

    # Annotate
    for i in range(len(COND_SHORT)):
        total = subst_vals[i] + unk_vals[i] + fa_vals[i]
        if total > 0:
            ax.text(i, total + 2, f'{total:.0f}%', ha='center', fontsize=9, fontweight='bold')
        if unk_vals[i] > 0:
            ax.text(i, subst_vals[i] + unk_vals[i]/2, f'{unk_vals[i]:.0f}%', ha='center',
                    fontsize=8, fontweight='bold', color='white')

    ax.set_xticks(x)
    ax.set_xticklabels(COND_SHORT, rotation=30, ha='right')
    ax.set_ylabel('Error Rate (%)')
    ax.set_title('Fig 7: Error Type Distribution Across Degradation Conditions', fontweight='bold')
    ax.legend(loc='upper right')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig7_error_distribution.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig7_error_distribution.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig7_error_distribution.png/pdf")


# ==============================================================================
# Fig 8: Brain-Mechanism Mapping
# ==============================================================================
def fig8_brain_mechanism_mapping():
    print("Generating Fig 8: Brain-Mechanism Mapping...")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    mapping = [
        ('Feature Extraction\n(VGG, Bottom-up)', 'Visual Cortex\n(V1/V2/V4)', 'Hierarchical feature detectors;\nfrom edges to complex patterns;\nfeedforward sensory processing', C_TEAL),
        ('Prototype Memory\n(Classifier Weights)', 'Long-Term Memory\n(Hippocampus/\nNeocortex)', 'Stores canonical representations;\ncontent-addressable retrieval;\npattern completion from cues', C_CORAL),
        ('Candidate Competition\n(Top-k Score Fusion)', 'Lateral Inhibition\n(Cortical Columns/\nWinner-Take-All)', 'Competitive dynamics suppress\nweaker alternatives;\namplifies signal-to-noise ratio', C_ORANGE),
        ('LIF Evidence\nAccumulation\n(V_t = leak*V_{t-1} + E_t)', 'Leaky Integrate-\nand-Fire Neuron\n(Gerstner et al.)', 'Temporal evidence integration;\nnoise filtered by leak;\nfires upon sustained activation', C_LIF),
        ('Reject / Correct\nMechanism\n(3-Condition Gate)', 'Metacognitive\nMonitoring\n(Prefrontal Cortex)', 'Uncertainty estimation;\nconflict detection;\noutputs [UNKNOWN] vs. forced guess', C_BLUE),
    ]

    for i, (brain_label, bio_label, desc, color) in enumerate(mapping):
        y = 5 - i * 1.1
        # BrainOCR box
        rect1 = FancyBboxPatch((0.5, y - 0.35), 2.8, 0.8, boxstyle="round,pad=0.1",
                               facecolor=color, edgecolor='white', linewidth=2, alpha=0.9)
        ax.add_patch(rect1)
        ax.text(1.9, y + 0.05, brain_label, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='white')

        # Arrow
        ax.annotate('', xy=(3.8, y + 0.05), xytext=(3.3, y + 0.05),
                    arrowprops=dict(arrowstyle='<->', color=C_GRAY, lw=2))

        # Biological box
        rect2 = FancyBboxPatch((3.9, y - 0.35), 2.8, 0.8, boxstyle="round,pad=0.1",
                               facecolor='#2C3E50', edgecolor='white', linewidth=2, alpha=0.85)
        ax.add_patch(rect2)
        ax.text(5.3, y + 0.05, bio_label, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color=C_GOLD)

        # Description
        ax.text(7.2, y + 0.05, desc, ha='left', va='center', fontsize=8, color='#555', style='italic')

    # Column headers
    ax.text(1.9, 5.5, 'BrainOCR Module', ha='center', fontsize=11, fontweight='bold', color=C_TEAL)
    ax.text(5.3, 5.5, 'Brain-Inspired Concept', ha='center', fontsize=11, fontweight='bold', color='#2C3E50')
    ax.text(8.6, 5.5, 'Functional Role', ha='left', fontsize=11, fontweight='bold', color='#555')

    ax.set_title('Fig 8: BrainOCR-LIF to Brain-Inspired Computing Mechanism Mapping',
                 fontweight='bold', fontsize=13, pad=15)
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig8_brain_mechanism_mapping.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig8_brain_mechanism_mapping.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig8_brain_mechanism_mapping.png/pdf")


# ==============================================================================
# Fig 9 (Bonus): LIF Membrane Potential Schematic
# ==============================================================================
def fig9_lif_schematic():
    print("Generating Fig 9 (bonus): LIF Schematic...")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    # Simulate LIF dynamics
    t = np.arange(0, 20)
    evidence = np.array([0.1, 0.15, 0.55, 0.6, 0.5, 0.1, 0.05, 0.08,
                         0.6, 0.65, 0.55, 0.5, 0.05, 0.1, 0.05, 0.08,
                         0.1, 0.05, 0.08, 0.05])
    leak = 0.7
    V = np.zeros(20)
    fire = np.zeros(20, dtype=bool)
    fired_at = []
    for i in range(20):
        if i == 0:
            V[i] = evidence[i]
        else:
            V[i] = leak * V[i-1] + evidence[i]
        if V[i] > 0.4 and i > 0 and V[i-1] > 0.4:
            fire[i] = True
            V[i] = 0
            fired_at.append(i)

    ax.stem(t, evidence, linefmt='C7-', markerfmt='ko', basefmt=' ', label='Evidence Input E(t)')
    ax.plot(t, V, 's-', color=C_LIF, lw=2.5, markersize=6, label='Membrane Potential V(t)')
    ax.axhline(y=0.4, color=C_CORAL, linestyle='--', lw=1.5, label='Fire Threshold = 0.4')
    # Mark firing events
    for ft in fired_at:
        ax.axvline(x=ft, color=C_GREEN, linestyle=':', alpha=0.7)
        ax.annotate('FIRE', xy=(ft, 0.42), ha='center', fontsize=8,
                    fontweight='bold', color=C_GREEN)

    # Annotate regions
    ax.annotate('Noise\n(short, decays)', xy=(1, V[1]), fontsize=8, color=C_GRAY,
                xytext=(1, V[1] + 0.2), ha='center',
                arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=0.8))
    ax.annotate('Sustained\nCharacter\nSignal', xy=(3.5, 0.5), fontsize=8, color=C_LIF,
                xytext=(3.5, 0.75), ha='center', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_LIF, lw=0.8))

    ax.set_xlabel('CTC Time Step')
    ax.set_ylabel('Potential / Evidence')
    ax.set_title('Fig 9: Leaky Integrate-and-Fire (LIF) Evidence Accumulation Dynamics',
                 fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 0.9)
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig9_lif_schematic.png'), facecolor='white')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig9_lif_schematic.pdf'), facecolor='white')
    plt.close()
    print("  Saved fig9_lif_schematic.png/pdf")


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    fig1_baseline_framework()
    fig2_brainocr_framework()
    fig3_testset_construction()
    fig4_accuracy_comparison()
    fig5_unknown_falseaccept()
    fig6_evidence_firingrate()
    fig7_error_distribution()
    fig8_brain_mechanism_mapping()
    fig9_lif_schematic()
    print(f'\nAll 9 figures saved to {OUTPUT_DIR}/')
    # List files
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f'  {f:50s} {size/1024:6.1f} KB')
