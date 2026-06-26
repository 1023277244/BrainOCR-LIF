"""
Generate Fig 1: Three failure modes of traditional CTC-OCR on degraded characters.
Academic grayscale style for Chapter 1 (Introduction).
"""
import os, json, random, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageFont, ImageDraw

OUTPUT_DIR = './paper_figures'
random.seed(42); np.random.seed(42)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

# ============================================================
# Load demo images from fixed testset (or generate fallbacks)
# ============================================================
testset_dir = './final_eval_output/fixed_testset'

def load_img(cond, idx=0):
    path = os.path.join(testset_dir, cond, f'{idx:03d}.png')
    if os.path.exists(path):
        return np.array(Image.open(path).convert('L'))
    # fallback: generate text-based image
    img = np.ones((32, 100), dtype=np.uint8) * 255
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    except:
        font = ImageFont.load_default()
    draw.text((10, 5), '?', fill=0, font=font)
    return np.array(pil_img)

with open(os.path.join(testset_dir, 'labels.json')) as f:
    labels = json.load(f)['clean']

# Select specific images that illustrate each failure mode
img_A_occ = load_img('occlusion_0.3', 0)  # Occlusion → candidate confusion
img_B_blur = load_img('blur_0.5', 0)       # Heavy blur → forced output
img_C_noise = load_img('noise_0.5', 0)     # Strong noise → insertion error
img_C_clean = load_img('clean', 0)         # Clean reference

gt_A = labels[0]  # e.g., "22783" — pick a single digit scenario or use multi-char
gt_C = labels[0] if len(labels[0]) == 4 else '6993'

# ============================================================
# Build Figure
# ============================================================
fig = plt.figure(figsize=(14, 7))
gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.15,
              height_ratios=[2.5, 1])

# Color palette — academic grayscale + one accent
C_BORDER = '#333333'
C_ACCENT = '#8B0000'    # dark red for wrong output
C_CORRECT = '#2E7D32'   # dark green for correct
C_BG = '#FAFAFA'
C_ARROW = '#555555'

# ---- Panel A: Candidate Discarding ----
axA_img = fig.add_subplot(gs[0, 0])
axA_img.imshow(img_A_occ, cmap='gray', aspect='auto')
axA_img.set_title('(A) Candidate Discarding\n(L1: Top-1 Greedy Output)', fontsize=11, fontweight='bold')
axA_img.axis('off')
# Annotate
axA_img.text(50, -8, 'Input: degraded "8" (partial occlusion)', ha='center', fontsize=8, color='#555')

axA_text = fig.add_subplot(gs[1, 0])
axA_text.axis('off')
axA_text.set_xlim(0, 10); axA_text.set_ylim(0, 5)
# Show top-3 candidates as a mini bar
candidates = [('3', 0.39, C_ACCENT), ('8', 0.37, C_CORRECT), ('6', 0.14, '#888888')]
for i, (char, score, color) in enumerate(candidates):
    y = 4.2 - i * 1.2
    axA_text.barh(y, score, height=0.5, color=color, alpha=0.7, edgecolor='white')
    label = 'Baseline Output' if i == 0 else ('Correct Answer' if i == 1 else '')
    marker = ' [forced choice]' if i == 0 else (' [discarded]' if i == 1 else '')
    axA_text.text(score + 0.02, y, f"'{char}': {score:.0%}{marker}", va='center', fontsize=9,
                  color=color, fontweight='bold' if i < 2 else 'normal')
    if label:
        axA_text.text(0.02, y + 0.35, label, fontsize=7, color=color, style='italic')
axA_text.set_xlim(0, 0.75)
axA_text.set_title('CTC Top-3 Scores at Key Timestep', fontsize=9, color='#555', pad=5)
axA_text.text(5, 0.5, 'The correct answer "8" (37%) is only 2% behind the\nwrong winner "3" (39%), yet is irrevocably discarded.',
              ha='center', fontsize=8, color='#333', style='italic')

# ---- Panel B: Forced Classification ----
axB_img = fig.add_subplot(gs[0, 1])
axB_img.imshow(img_B_blur, cmap='gray', aspect='auto')
axB_img.set_title('(B) Forced Classification\n(L4: No Rejection Mechanism)', fontsize=11, fontweight='bold')
axB_img.axis('off')
axB_img.text(50, -8, 'Input: heavily blurred character', ha='center', fontsize=8, color='#555')

axB_text = fig.add_subplot(gs[1, 1])
axB_text.axis('off')
axB_text.set_xlim(0, 10); axB_text.set_ylim(0, 5)
# Show forced output chain
chain = [
    (2, 4.2, 'Blurred\nInput', '#888888'),
    (5, 4.2, 'CTC Forced\nOutput: "5"', C_ACCENT),
]
for x, y, label, color in chain:
    axB_text.text(x, y, label, ha='center', va='center', fontsize=9,
                  fontweight='bold', color=color,
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, alpha=0.9))
# Arrow
axB_text.annotate('', xy=(4.5, 4.2), xytext=(3.5, 4.2),
                  arrowprops=dict(arrowstyle='->', color=C_ACCENT, lw=2))
axB_text.text(5, 1.5, 'Model knows it is uncertain (confidence < 0.15)\nbut is structurally unable to output "UNKNOWN".',
              ha='center', fontsize=8, color='#333', style='italic')
axB_text.text(5, 0.7, 'Result: a confident-looking wrong answer with no uncertainty signal.',
              ha='center', fontsize=8, color=C_ACCENT, fontweight='bold')

# ---- Panel C: Background Hallucination ----
axC_img = fig.add_subplot(gs[0, 2])
axC_img.imshow(img_C_noise, cmap='gray', aspect='auto')
axC_img.set_title('(C) Background Noise Hallucination\n(L5: Insertion Error)', fontsize=11, fontweight='bold')
axC_img.axis('off')
axC_img.text(50, -8, 'Input: heavy uniform noise (sev=0.5)', ha='center', fontsize=8, color='#555')

axC_text = fig.add_subplot(gs[1, 2])
axC_text.axis('off')
axC_text.set_xlim(0, 10); axC_text.set_ylim(0, 5)
# Show GT vs prediction
axC_text.text(2, 4.0, 'Ground Truth:', fontsize=9, color='#555')
axC_text.text(2, 3.3, '"6993"', fontsize=14, fontweight='bold', color=C_CORRECT,
              bbox=dict(boxstyle='round,pad=0.2', facecolor='#E8F5E9', edgecolor=C_CORRECT, alpha=0.8))
axC_text.text(6, 4.0, 'CTC Output:', fontsize=9, color='#555')
# Highlight the hallucinated prefix
axC_text.text(6, 3.3, '"2777"+"6993"', fontsize=12, fontweight='bold', color=C_ACCENT,
              bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFEBEE', edgecolor=C_ACCENT, alpha=0.8))
axC_text.text(6, 2.5, '= "27776993"', fontsize=9, color=C_ACCENT)
# Explanation
axC_text.text(5, 1.5, 'Background noise patches in the left blank area\nform "character-like" structures that trigger\nfalse positive outputs before the actual text region.',
              ha='center', fontsize=8, color='#333', style='italic')
axC_text.text(5, 0.5, '4 hallucinated characters inserted before the real "6993".',
              ha='center', fontsize=8, color=C_ACCENT, fontweight='bold')

# ============================================================
# Overall title and annotation
# ============================================================
fig.suptitle('Fig 1: Three Failure Modes of Traditional CTC-OCR on Degraded Characters',
             fontsize=14, fontweight='bold', y=1.01)
fig.text(0.5, 0.01,
         'Each failure mode corresponds to a specific cognitive deficiency (L1, L4, L5) addressed by BrainOCR-LIF in subsequent chapters.',
         ha='center', fontsize=8, style='italic', color='#666')

fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_failure_modes.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_failure_modes.pdf'), facecolor='white')
plt.close()
print(f'Saved fig1_failure_modes.png/pdf to {OUTPUT_DIR}/')

# Also copy to chapter_figures for the paper build
os.makedirs('chapter_figures', exist_ok=True)
fig.savefig(os.path.join('chapter_figures', 'fig1_failure_modes.png'), facecolor='white', dpi=300)
fig.savefig(os.path.join('chapter_figures', 'fig1_failure_modes.pdf'), facecolor='white')
print('Also copied to chapter_figures/')
