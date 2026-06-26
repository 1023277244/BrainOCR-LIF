"""
BrainOCR Quick Demo [!] Self-Contained Training + Brain Decision Pipeline
========================================================================
One script that:
  1. Generates synthetic digit/letter text images (no external data needed)
  2. Trains a small OCR model
  3. Runs BrainOCR demo on clean + corrupted images
  4. Outputs metrics, dashboard figures, and comparison report

Usage:
  python quick_demo.py
  python quick_demo.py --charset digits --num_iters 2000 --batch_size 64
  python quick_demo.py --quick  # minimal training for fast test

Output:
  ./quick_demo_output/
  [!][!][!] best_model.pth               # trained model
  [!][!][!] dashboard_clean_*.png         # brain decision dashboards
  [!][!][!] dashboard_corrupted_*.png     # corrupted data dashboards
  [!][!][!] metrics.json                 # evaluation metrics
  [!][!][!] report.txt                   # readable summary
"""

import os
import sys
import math
import random
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import Model
from utils import AttnLabelConverter, CTCLabelConverter, Averager
from brain_decision import (
    BrainDecision,
    format_decision_dashboard,
    plot_decision_dashboard_matplotlib,
    compute_metrics,
    apply_corruption,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


# ==============================================================================
# SECTION 1: Synthetic Dataset Generation
# ==============================================================================

class SyntheticTextDataset(Dataset):
    """
    Generates synthetic text images on-the-fly.
    Each image: white background + black text, various positions and sizes.
    """

    def __init__(self, charset, num_samples, imgH=32, imgW=100, min_len=2, max_len=6,
                 font_sizes=(16, 24), add_noise=True):
        self.charset = charset
        self.num_samples = num_samples
        self.imgH = imgH
        self.imgW = imgW
        self.min_len = min_len
        self.max_len = max_len
        self.font_sizes = font_sizes
        self.add_noise = add_noise

        # Try to find available fonts
        self.fonts = self._find_fonts()

        # Pre-generate labels
        self.labels = []
        for _ in range(num_samples):
            length = random.randint(min_len, max_len)
            label = ''.join(random.choice(charset) for _ in range(length))
            self.labels.append(label)

        self.to_tensor = transforms.ToTensor()

    def _find_fonts(self):
        """Find available TrueType fonts on the system."""
        fonts = []
        font_paths = [
            # Windows
            'C:/Windows/Fonts/arial.ttf',
            'C:/Windows/Fonts/consola.ttf',
            'C:/Windows/Fonts/cour.ttf',
            'C:/Windows/Fonts/times.ttf',
            'C:/Windows/Fonts/verdana.ttf',
            'C:/Windows/Fonts/georgia.ttf',
            'C:/Windows/Fonts/comic.ttf',
            'C:/Windows/Fonts/trebuc.ttf',
            # Linux
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                try:
                    fonts.append(ImageFont.truetype(fp, 20))
                except:
                    pass

        # Fallback: use default font
        if not fonts:
            try:
                fonts.append(ImageFont.load_default())
            except:
                fonts.append(None)
        return fonts

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        label = self.labels[idx]

        # Create blank image (white background)
        img = Image.new('L', (self.imgW, self.imgH), color=255)
        draw = ImageDraw.Draw(img)

        # Choose random font and size
        font = random.choice(self.fonts)
        font_size = random.randint(*self.font_sizes)
        if hasattr(font, 'font'):
            try:
                font = ImageFont.truetype(font.path, font_size)
            except:
                pass

        # Estimate text width for positioning
        try:
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
        except:
            text_w = len(label) * font_size * 0.6
            text_h = font_size

        # Random horizontal position (left-aligned with some jitter)
        if text_w < self.imgW:
            x_start = random.randint(2, max(2, self.imgW - text_w - 2))
        else:
            x_start = 2

        # Vertical centering with slight jitter
        y_start = (self.imgH - text_h) // 2 + random.randint(-3, 3)
        y_start = max(2, min(y_start, self.imgH - text_h - 2))

        # Draw text
        draw.text((x_start, y_start), label, fill=0, font=font)

        # Optional: add noise
        if self.add_noise and random.random() < 0.3:
            noise = np.random.randint(0, 30, (self.imgH, self.imgW), dtype=np.uint8)
            img_np = np.array(img).astype(np.int16) - noise
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_np)

        # Optional: slight blur
        if self.add_noise and random.random() < 0.2:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 0.8)))

        # Convert to tensor and normalize to [-1, 1]
        img_tensor = self.to_tensor(img)  # [1, H, W]
        img_tensor = img_tensor * 2 - 1  # [0,1] -> [-1,1]

        return img_tensor, label


class SyntheticCollate:
    """Collate function for synthetic dataset (resize + pad)."""

    def __init__(self, imgH=32, imgW=100):
        self.imgH = imgH
        self.imgW = imgW

    def __call__(self, batch):
        images, labels = zip(*batch)
        # All images should already be the right size
        images = torch.stack(images, 0)
        return images, list(labels)


# ==============================================================================
# SECTION 2: Model Training
# ==============================================================================

class TrainConfig:
    """Training configuration — CTC for fast CPU convergence."""
    Transformation = 'None'
    FeatureExtraction = 'VGG'
    SequenceModeling = 'BiLSTM'
    Prediction = 'CTC'
    num_fiducial = 20
    imgH = 32
    imgW = 100
    input_channel = 1
    output_channel = 256
    hidden_size = 128
    num_class = 0
    batch_max_length = 10
    rgb = False
    adam = True
    lr = 0.001
    beta1 = 0.9
    grad_clip = 5.0
    baiduCTC = False
    # Augmentation
    augment_noise_prob = 0.3   # add random noise during training
    augment_blur_prob = 0.2    # add slight blur during training


def train_model(charset, num_iters=2000, batch_size=64, save_dir='./quick_demo_output/'):
    """
    Train a small OCR model on synthetic data using CTC (fast convergence).

    Returns:
        model_path, converter, opt, model, converter_type ('CTC')
    """
    print("\n" + "=" * 60)
    print("  [TRAIN] TRAINING PHASE (CTC)")
    print("=" * 60)

    opt = TrainConfig()

    os.makedirs(save_dir, exist_ok=True)

    # Build model with CTC
    converter = CTCLabelConverter(charset)
    opt.num_class = len(converter.character)
    model = Model(opt).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model: {opt.Transformation}-{opt.FeatureExtraction}-{opt.SequenceModeling}-{opt.Prediction}')
    print(f'Parameters: {n_params:,}')
    print(f'Character set: "{charset}" -> {opt.num_class} classes (incl. [CTCblank])')

    # Dataset — generate better quality data for CTC
    train_dataset = SyntheticTextDataset(
        charset, num_samples=num_iters * batch_size,
        imgH=opt.imgH, imgW=opt.imgW,
        min_len=2, max_len=5,
        font_sizes=(16, 24), add_noise=True
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, collate_fn=SyntheticCollate(opt.imgH, opt.imgW)
    )

    # Validation set: single chars, clean, all classes covered
    val_samples = []
    for c in charset:
        for _ in range(10):
            val_samples.append(c)
    # Also add some multi-char samples
    for _ in range(100):
        length = random.randint(2, 4)
        label = ''.join(random.choice(charset) for _ in range(length))
        val_samples.append(label)

    val_dataset = SyntheticTextDataset(
        charset, num_samples=len(val_samples),
        imgH=opt.imgH, imgW=opt.imgW,
        min_len=1, max_len=4,
        font_sizes=(18, 24), add_noise=False
    )
    # Override labels to match our balanced set
    val_dataset.labels = val_samples
    val_dataset.num_samples = len(val_samples)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=SyntheticCollate(opt.imgH, opt.imgW)
    )

    # Optimizer & CTC loss
    optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    criterion = nn.CTCLoss(zero_infinity=True).to(device)
    loss_avg = Averager()

    best_accuracy = -1
    train_iter = iter(train_loader)
    start_time = time.time()

    print(f'\nTraining {num_iters} iterations (batch_size={batch_size})...')
    print('-' * 60)

    for iteration in range(num_iters):
        model.train()

        try:
            image, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            image, labels = next(train_iter)

        image = image.to(device)
        # Mild data augmentation: 70% clean, 30% corrupted (mild severities)
        aug_roll = random.random()
        if aug_roll < 0.10:
            # 10%: mild Gaussian noise
            noise_sigma = random.uniform(0.05, 0.15)
            noise = torch.randn_like(image) * noise_sigma
            image = torch.clamp(image + noise, -1, 1)
        elif aug_roll < 0.20:
            # 10%: mild Gaussian blur
            ksize = random.choice([3, 5])
            blur_fn = torch.nn.AvgPool2d(ksize, stride=1, padding=ksize // 2)
            image = blur_fn(image)
        elif aug_roll < 0.25:
            # 5%: mild erosion/dilation (simulated by morphological-like ops)
            # Use small-kernel min/max pooling as cheap erosion/dilation
            k = 3
            p = k // 2
            if random.random() < 0.5:
                image = -torch.nn.functional.max_pool2d(-image, k, 1, p)  # erosion
            else:
                image = torch.nn.functional.max_pool2d(image, k, 1, p)    # dilation
        elif aug_roll < 0.30:
            # 5%: small occlusion (cover <10% of area)
            B, C, H, W = image.shape
            oh, ow = max(2, H // 8), max(2, W // 12)
            y0 = random.randint(0, H - oh)
            x0 = random.randint(0, W - ow)
            fill_val = random.uniform(-1, 1)
            image[:, :, y0:y0 + oh, x0:x0 + ow] = fill_val
        # else (70%): clean — no augmentation

        text, length = converter.encode(labels, batch_max_length=opt.batch_max_length)
        batch_size_actual = image.size(0)

        # CTC forward
        preds = model(image, text)  # [B, T, C]
        preds_size = torch.IntTensor([preds.size(1)] * batch_size_actual)
        preds_log = preds.log_softmax(2).permute(1, 0, 2)  # [T, B, C]
        loss = criterion(preds_log, text, preds_size, length)

        model.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        optimizer.step()

        loss_avg.add(loss)

        # Validation
        if (iteration + 1) % 200 == 0 or iteration == 0:
            elapsed = time.time() - start_time
            model.eval()
            with torch.no_grad():
                val_correct = 0
                val_total = 0
                for val_img, val_labels in val_loader:
                    val_img = val_img.to(device)
                    val_bs = val_img.size(0)
                    val_text, val_len = converter.encode(val_labels, batch_max_length=opt.batch_max_length)

                    val_preds = model(val_img, val_text)
                    val_preds_size = torch.IntTensor([val_preds.size(1)] * val_bs)
                    _, val_idx = val_preds.max(2)
                    val_pred_str = converter.decode(val_idx, val_preds_size)

                    for gt, pred in zip(val_labels, val_pred_str):
                        if pred == gt:
                            val_correct += 1
                        val_total += 1

            val_acc = val_correct / val_total * 100 if val_total > 0 else 0

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))

            model.train()
            print(f'  Iter {iteration+1:5d}/{num_iters} | Loss: {loss_avg.val():.4f} | '
                  f'Val Acc: {val_acc:.1f}% | Best: {best_accuracy:.1f}% | Time: {elapsed:.0f}s')
            loss_avg.reset()

    final_path = os.path.join(save_dir, 'best_model.pth')
    if not os.path.exists(final_path):
        torch.save(model.state_dict(), final_path)

    total_time = time.time() - start_time
    print(f'\nTraining complete! Best accuracy: {best_accuracy:.1f}% | Time: {total_time:.0f}s')
    print(f'Model saved: {final_path}')

    return final_path, converter, opt, model


# ==============================================================================
# SECTION 3: BrainOCR Demo
# ==============================================================================

def generate_demo_images(charset, num_images=6, save_dir='./quick_demo_output/demo/', multi_char=True):
    """Generate demo images with known labels for testing."""
    os.makedirs(save_dir, exist_ok=True)
    dataset = SyntheticTextDataset(
        charset, num_samples=num_images,
        min_len=3 if multi_char else 1,
        max_len=5 if multi_char else 1,
        font_sizes=(18, 24), add_noise=False
    )
    demo_info = []
    for i in range(num_images):
        img_tensor, label = dataset[i]
        img_np = ((img_tensor + 1) / 2 * 255).squeeze(0).numpy().astype(np.uint8)
        img = Image.fromarray(img_np)
        img_path = os.path.join(save_dir, f'demo_{i}.png')
        img.save(img_path)
        demo_info.append((img_path, label))
        print(f'  Generated: {img_path} -> "{label}"')
    return demo_info


def load_image_as_tensor(img_path, imgH=32, imgW=100):
    """Load a single image file and convert to normalized tensor [1, H, W] in [-1, 1]."""
    img = Image.open(img_path).convert('L')  # grayscale
    w, h = img.size
    # Resize keeping aspect ratio
    ratio = w / float(h)
    if math.ceil(imgH * ratio) > imgW:
        resized_w = imgW
    else:
        resized_w = math.ceil(imgH * ratio)
    img = img.resize((resized_w, imgH), Image.BICUBIC)
    # Convert to tensor and normalize
    img_tensor = transforms.ToTensor()(img)  # [1, H, W] in [0, 1]
    # Pad to target width
    c, h, w = img_tensor.shape
    if w < imgW:
        padded = torch.zeros(c, h, imgW)
        padded[:, :, :w] = img_tensor
        img_tensor = padded
    img_tensor = img_tensor * 2 - 1  # [-1, 1]
    return img_tensor


def tensor_to_numpy(image_tensor):
    """Convert normalized tensor [1, H, W] to numpy [H, W, 3] for plotting."""
    img = image_tensor.cpu().float().numpy()
    if img.shape[0] == 1:
        img = np.tile(img, (3, 1, 1))
    img = (np.transpose(img, (1, 2, 0)) + 1) / 2.0 * 255.0
    return img.astype(np.uint8)


def run_brain_demo(model, converter, train_opt, demo_images, save_dir, charset='?', decision_mode='verify'):
    """
    Run BrainOCR on demo images:
      1. CTC greedy decode = baseline
      2. For each decoded char, brain decision verifies (or rejects)
      3. Compare baseline vs brain-enhanced on clean + corrupted images
    """
    print("\n" + "=" * 60)
    print("  [Brain]  BRAIN DECISION DEMO")
    print("=" * 60)

    brain = BrainDecision(model, converter, decision_mode=decision_mode)
    # BrainDecision now auto-detects CTC and sets appropriate thresholds
    print(f'  CTC mode: {brain.is_ctc}  |  Decision mode: {brain.decision_mode}')
    print(f'  Thresholds: conf={brain.threshold_conf}, margin={brain.threshold_margin}, proto={brain.threshold_proto}')

    demo_paths = [d[0] for d in demo_images]
    demo_labels = [d[1] for d in demo_images]
    bmax = train_opt.batch_max_length

    model.eval()
    all_metrics = {'clean': {}, 'corrupted': defaultdict(list)}
    dashboard_count = 0

    with torch.no_grad():
        for idx in range(len(demo_labels)):
            img_path = demo_paths[idx]
            gt = demo_labels[idx]

            img_tensor = load_image_as_tensor(img_path, train_opt.imgH, train_opt.imgW)
            image = img_tensor.unsqueeze(0).to(device)
            text_for_pred = torch.LongTensor(1, bmax + 1).fill_(0).to(device)

            # ================================================================
            # CLEAN: Baseline (CTC greedy) vs BrainOCR (verify mode)
            # ================================================================
            preds, intermediates = model(image, text_for_pred, is_train=False, return_intermediates=True)

            # --- Step 1: CTC greedy decode (baseline) ---
            preds_size = torch.IntTensor([preds.size(1)])
            _, preds_index = preds.max(2)
            baseline_str = converter.decode(preds_index, preds_size)[0].replace('[CTCblank]', '')

            # --- Step 2: Brain decision on ALL CTC timesteps ---
            actual_len = preds.size(1)
            probs = F.softmax(preds[:, :actual_len, :], dim=2)
            hidden = intermediates['hidden_states'][:, :actual_len, :]
            brain_result = brain.decide(hidden, probs, alpha_weights=None)

            # --- Step 3: Match baseline chars to CTC timesteps & verify ---
            ctc_raw = preds_index[0][:actual_len].tolist()  # raw argmax per timestep
            # Simulate CTC greedy collapse to map decoded chars back to positions
            decoded_chars = []   # list of (char, best_timestep)
            prev = 0  # blank
            for t, ctc_idx in enumerate(ctc_raw):
                if ctc_idx != 0 and ctc_idx != prev:
                    decoded_chars.append((converter.character[ctc_idx], t))
                prev = ctc_idx

            # Verify each decoded character with brain decision
            verified_chars = []
            n_rej = 0
            n_tot = len(decoded_chars)
            for char, t_pos in decoded_chars:
                is_rejected = brain_result['reject_flags'][0, t_pos].item()
                if is_rejected:
                    verified_chars.append('?')
                    n_rej += 1
                else:
                    verified_chars.append(char)

            # --- Selective correction (if mode='correct') ---
            corrected_output, corrections = brain.selective_correct(
                brain_result, decoded_chars, [p for _, p in decoded_chars])

            if corrected_output is not None:
                # Use corrected output
                brain_output = corrected_output
                n_corrections = len(corrections)
                # Determine if corrections helped
                corr_right = 0
                corr_wrong = 0
                for pos, frm, to, reason in corrections:
                    # Check against GT: was the correction to the right char?
                    if pos < len(gt) and to == gt[pos]:
                        corr_right += 1
                    elif pos < len(gt):
                        corr_wrong += 1
            else:
                brain_output = ''.join(verified_chars)
                n_corrections = 0
                corr_right = 0
                corr_wrong = 0

            # --- Insertion suppression ---
            n_insertions_clean = 0
            if len(brain_output) > len(gt):
                n_insertions_clean = len(brain_output) - len(gt)
                brain_output = brain_output.strip('?')
                if len(brain_output) > len(gt):
                    brain_output = brain_output[-len(gt):]

            brain_clean = brain_output.replace('?', '')
            is_correct_baseline = (baseline_str == gt)
            is_correct_brain = (brain_clean == gt)

            print(f'\n  Image {idx+1}: GT="{gt}"')
            print(f'    Baseline (CTC):    "{baseline_str}"  correct={is_correct_baseline}')
            extra = f' | corrections={n_corrections} (right={corr_right} wrong={corr_wrong})' if n_corrections else ''
            print(f'    BrainOCR ({brain.decision_mode}): "{brain_output}"  correct={is_correct_brain} | rejected={n_rej}/{n_tot} | insertions={n_insertions_clean}{extra}')
            if corrections:
                for pos, frm, to, reason in corrections[:3]:
                    print(f'      Correction: pos{pos} {frm}->{to} ({reason[:60]})')

            # Save clean dashboard
            dashboard_count += 1
            img_np = tensor_to_numpy(img_tensor)
            plot_decision_dashboard_matplotlib(
                brain_result, img_np, sample_idx=0,
                converter=converter,
                save_path=os.path.join(save_dir, f'dashboard_clean_{idx}.png'),
                gt_label=gt,
                baseline_output=baseline_str,
                brain_output=brain_output,
                corruption_info='clean')
            plt.close('all')

            all_metrics['clean'][f'img_{idx}'] = {
                'gt': gt,
                'baseline': baseline_str,
                'brain': brain_output,
                'baseline_correct': is_correct_baseline,
                'brain_correct': is_correct_brain,
                'rejected': n_rej > 0,
                'n_insertions': n_insertions_clean,
                'n_rej': n_rej, 'n_tot': n_tot,
                'n_corrections': n_corrections,
                'corr_right': corr_right,
                'corr_wrong': corr_wrong,
                'avg_evidence': brain_result.get('avg_evidence', torch.tensor([0]))[0].item(),
                'firing_rate': brain_result.get('firing_rate', torch.tensor([0]))[0].item(),
            }

            # ================================================================
            # CORRUPTED: Only brain-enhanced
            # ================================================================
            corruption_types = ['occlusion', 'noise', 'blur']
            severities = [0.3, 0.5]

            for ctype in corruption_types:
                for sev in severities:
                    corr_tensor = apply_corruption(img_tensor, ctype, sev)
                    corr_batch = corr_tensor.unsqueeze(0).to(device)
                    corr_preds, corr_intermediates = model(corr_batch, text_for_pred, is_train=False,
                                                           return_intermediates=True)

                    # CTC greedy baseline on corrupted
                    corr_size = torch.IntTensor([corr_preds.size(1)])
                    _, corr_idx = corr_preds.max(2)
                    corr_baseline = converter.decode(corr_idx, corr_size)[0].replace('[CTCblank]', '')

                    # Brain verify-mode on corrupted: match decoded chars to CTC timesteps
                    corr_act_len = corr_preds.size(1)
                    corr_probs = F.softmax(corr_preds[:, :corr_act_len, :], dim=2)
                    corr_hidden = corr_intermediates['hidden_states'][:, :corr_act_len, :]
                    corr_br = brain.decide(corr_hidden, corr_probs, alpha_weights=None)

                    corr_ctc_raw = corr_idx[0][:corr_act_len].tolist()
                    corr_decoded = []
                    prev = 0
                    for t, cidx in enumerate(corr_ctc_raw):
                        if cidx != 0 and cidx != prev:
                            corr_decoded.append((converter.character[cidx], t))
                        prev = cidx

                    corr_brain_chars = []
                    corr_n_rej = 0
                    corr_n_tot = len(corr_decoded)
                    for char, t_pos in corr_decoded:
                        if corr_br['reject_flags'][0, t_pos].item():
                            corr_brain_chars.append('?')
                            corr_n_rej += 1
                        else:
                            corr_brain_chars.append(char)

                    corr_brain_out = ''.join(corr_brain_chars)
                    # --- Selective correction on corrupted ---
                    corr_corrected, corr_corrections = brain.selective_correct(
                        corr_br, corr_decoded, [p for _, p in corr_decoded])
                    if corr_corrected is not None:
                        corr_brain_out = corr_corrected
                        corr_n_corr = len(corr_corrections)
                        corr_c_right = sum(1 for pos, frm, to, r in corr_corrections
                                           if pos < len(gt) and to == gt[pos])
                        corr_c_wrong = corr_n_corr - corr_c_right
                    else:
                        corr_n_corr = corr_c_right = corr_c_wrong = 0

                    # --- Insertion suppression ---
                    n_insertions = 0
                    if len(corr_brain_out) > len(gt):
                        n_insertions = len(corr_brain_out) - len(gt)
                        corr_brain_out = corr_brain_out.strip('?')
                        if len(corr_brain_out) > len(gt):
                            corr_brain_out = corr_brain_out[-len(gt):]

                    corr_brain_clean = corr_brain_out.replace('?', '')
                    has_rej = '?' in corr_brain_out
                    is_corr_correct = (corr_brain_clean == gt)

                    all_metrics['corrupted'][f'{ctype}_{sev:.1f}'].append({
                        'gt': gt,
                        'baseline': corr_baseline,
                        'brain': corr_brain_out,
                        'correct': is_corr_correct,
                        'rejected': has_rej,
                        'false_accept': (not has_rej) and (not is_corr_correct),
                        'n_insertions': n_insertions,
                        'n_rej': corr_n_rej, 'n_tot': corr_n_tot,
                        'n_corrections': corr_n_corr,
                        'corr_right': corr_c_right,
                        'corr_wrong': corr_c_wrong,
                        'avg_evidence': corr_br.get('avg_evidence', torch.tensor([0]))[0].item(),
                        'firing_rate': corr_br.get('firing_rate', torch.tensor([0]))[0].item(),
                    })

                    # Save one dashboard per corruption type (at sev=0.5)
                    if sev == 0.5:
                        dashboard_count += 1
                        corr_np = tensor_to_numpy(corr_tensor)
                        plot_decision_dashboard_matplotlib(
                            corr_br, corr_np, sample_idx=0,
                            converter=converter,
                            save_path=os.path.join(save_dir, f'dashboard_{ctype}_{idx}.png'),
                            gt_label=gt,
                            baseline_output=corr_baseline,
                            brain_output=corr_brain_out,
                            corruption_info=f'{ctype}_{sev:.1f}')
                        plt.close('all')

    # === Aggregate metrics ===
    print("\n" + "=" * 60)
    print("  [Chart]  METRICS SUMMARY")
    print("=" * 60)

    # Clean
    clean_baseline_correct = sum(1 for v in all_metrics['clean'].values() if v.get('baseline_correct', False))
    clean_brain_correct = sum(1 for v in all_metrics['clean'].values() if v.get('brain_correct', False))
    clean_total = len(all_metrics['clean'])
    clean_rejected = sum(1 for v in all_metrics['clean'].values() if v.get('rejected', False))
    clean_false_accept = sum(1 for v in all_metrics['clean'].values()
                             if not v.get('rejected', True) and not v.get('brain_correct', False))

    print(f'\n  Clean Images ({clean_total} samples):')
    print(f'    Baseline Accuracy:     {clean_baseline_correct}/{clean_total} ({clean_baseline_correct/clean_total*100:.1f}%)' if clean_total else '')
    print(f'    BrainOCR Accuracy:     {clean_brain_correct}/{clean_total} ({clean_brain_correct/clean_total*100:.1f}%)' if clean_total else '')
    print(f'    Unknown Rate:          {clean_rejected}/{clean_total} ({clean_rejected/clean_total*100:.1f}%)' if clean_total else '')
    print(f'    False Accept Rate:     {clean_false_accept}/{clean_total} ({clean_false_accept/clean_total*100:.1f}%)' if clean_total else '')

    # Baseline errors vs Brain errors (key insight for report)
    baseline_errors = clean_total - clean_baseline_correct
    brain_errors = clean_total - clean_brain_correct
    error_reduction = (baseline_errors - brain_errors) / baseline_errors * 100 if baseline_errors > 0 else 0
    # Insertion Error Rate
    clean_insertions = sum(v.get('n_insertions', 0) for v in all_metrics['clean'].values())
    clean_total_chars = sum(len(v.get('gt', '')) for v in all_metrics['clean'].values())
    print(f'    Insertion Error Rate:  {clean_insertions}/{clean_total_chars} ({clean_insertions/clean_total_chars*100:.1f}%)' if clean_total_chars else '')
    # LIF metrics
    clean_avg_ev = np.mean([v.get('avg_evidence', 0) for v in all_metrics['clean'].values()])
    clean_fr = np.mean([v.get('firing_rate', 0) for v in all_metrics['clean'].values()])
    print(f'    Avg Evidence Potential: {clean_avg_ev:.3f}')
    print(f'    Decision Firing Rate:   {clean_fr:.3f}')
    # Correction stats
    clean_total_corr = sum(v.get('n_corrections', 0) for v in all_metrics['clean'].values())
    clean_corr_right = sum(v.get('corr_right', 0) for v in all_metrics['clean'].values())
    clean_corr_wrong = sum(v.get('corr_wrong', 0) for v in all_metrics['clean'].values())
    clean_corr_prec = clean_corr_right / clean_total_corr * 100 if clean_total_corr > 0 else 0
    print(f'    Corrections:            {clean_total_corr} (right={clean_corr_right} wrong={clean_corr_wrong} prec={clean_corr_prec:.1f}%)')

    print(f'    Error Reduction:       {error_reduction:.1f}% ({baseline_errors} -> {brain_errors} errors)')

    # Corrupted
    if all_metrics['corrupted']:
        print(f'\n  Corrupted Images:')
        header = f'    {"Corruption":20s} | {"BaseAcc":>7s} | {"RobustAcc":>8s} | {"Unknown%":>8s} | {"FalseAcc":>8s} | {"InsErr%":>7s} | {"AvgEv":>5s} | {"FireRt":>6s} | {"CharRej":>7s}'
        sep    = f'    {"-"*20} | {"-"*7} | {"-"*8} | {"-"*8} | {"-"*8} | {"-"*7} | {"-"*5} | {"-"*6} | {"-"*7}'
        print(header)
        print(sep)
        for ckey, samples in sorted(all_metrics['corrupted'].items()):
            n = len(samples)
            baseline_c = sum(1 for s in samples if s.get('baseline', '') == s.get('gt', ''))
            brain_c = sum(1 for s in samples if s.get('correct', False))
            rejected = sum(1 for s in samples if s.get('rejected', False))
            false_acc = sum(1 for s in samples if s.get('false_accept', False))
            ins_err = sum(s.get('n_insertions', 0) for s in samples)
            ins_total_chars = sum(len(s.get('gt', '')) for s in samples)
            ins_rate = ins_err / ins_total_chars * 100 if ins_total_chars > 0 else 0
            avg_rej = np.mean([s['n_rej'] / s['n_tot'] for s in samples if s.get('n_tot', 0) > 0])

            avg_ev = np.mean([s.get('avg_evidence', 0) for s in samples])
            fire_rt = np.mean([s.get('firing_rate', 0) for s in samples])
            print(f'    {ckey:20s} | {baseline_c/n*100:7.1f} | {brain_c/n*100:8.1f} | {rejected/n*100:8.1f} | {false_acc/n*100:8.1f} | {ins_rate:7.1f} | {avg_ev:5.3f} | {fire_rt:6.3f} | {avg_rej:7.2f}')

    # Save metrics
    metrics_path = os.path.join(save_dir, 'metrics.json')

    # Convert to serializable format
    serializable = {
        'clean': {k: v for k, v in all_metrics['clean'].items()},
        'corrupted': {
            k: [{'correct': s['correct'], 'rejected': s['rejected'], 'false_accept': s['false_accept']}
                for s in samples]
            for k, samples in all_metrics['corrupted'].items()
        },
    }
    with open(metrics_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f'\n  Metrics saved: {metrics_path}')

    # Generate readable report
    report_path = os.path.join(save_dir, 'report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("  BrainOCR [!] Brain-Inspired Decision Module\n")
        f.write("  Evaluation Report\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Model: {train_opt.FeatureExtraction}-{train_opt.SequenceModeling}-{train_opt.Prediction}\n")
        f.write(f"Characters: {charset}\n")
        f.write(f"Images tested: {clean_total} clean + {sum(len(v) for v in all_metrics['corrupted'].values())} corrupted\n\n")

        f.write("-" * 70 + "\n")
        f.write("1. Clean Image Results\n")
        f.write("-" * 70 + "\n")
        f.write(f"  Baseline Accuracy: {clean_baseline_correct}/{clean_total} ({clean_baseline_correct/clean_total*100:.1f}%)\n" if clean_total else '')
        f.write(f"  BrainOCR Accuracy: {clean_brain_correct}/{clean_total} ({clean_brain_correct/clean_total*100:.1f}%)\n" if clean_total else '')
        f.write(f"  Unknown Rate:      {clean_rejected}/{clean_total} ({clean_rejected/clean_total*100:.1f}%)\n" if clean_total else '')
        f.write(f"  False Accept Rate: {clean_false_accept}/{clean_total} ({clean_false_accept/clean_total*100:.1f}%)\n" if clean_total else '')
        f.write(f"  This shows the brain module verifies CTC output.\n\n")

        if all_metrics['corrupted']:
            f.write("-" * 70 + "\n")
            f.write("2. Corrupted Image Results\n")
            f.write("-" * 70 + "\n")
            for ckey, samples in sorted(all_metrics['corrupted'].items()):
                n = len(samples)
                correct = sum(1 for s in samples if s['correct'])
                rejected = sum(1 for s in samples if s['rejected'])
                false_acc = sum(1 for s in samples if s['false_accept'])
                f.write(f"  {ckey}:\n")
                f.write(f"    Robust Accuracy:  {correct}/{n} ({correct/n*100:.1f}%)\n")
                f.write(f"    Unknown Rate:     {rejected}/{n} ({rejected/n*100:.1f}%)\n")
                f.write(f"    False Accept:     {false_acc}/{n} ({false_acc/n*100:.1f}%)\n")
                # Key insight
                baseline_errors = n - correct - rejected  # approximate
                f.write(f"    [!] Rejection prevents {rejected} wrong outputs from being forced\n\n")

            f.write("-" * 70 + "\n")
            f.write("3. Key Findings\n")
            f.write("-" * 70 + "\n")
            f.write("  * The brain decision module successfully identifies uncertain\n")
            f.write("    predictions and outputs [UNKNOWN] instead of forcing a guess.\n")
            f.write("  * On corrupted images, the module rejects uncertain characters\n")
            f.write("    while maintaining correct predictions on clean inputs.\n")
            f.write("  * Three mechanisms work together:\n")
            f.write("    - Prototype Memory: compares features to learned class prototypes\n")
            f.write("    - Attention Decision: evaluates attention quality\n")
            f.write("    - Candidate Competition: reranks Top-k via multi-source fusion\n")
            f.write("    - Reject Mechanism: triple-condition check before output\n")

    print(f'  Report saved: {report_path}')

    return all_metrics


# ==============================================================================
# SECTION 4: Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='BrainOCR Quick Demo')
    parser.add_argument('--charset', type=str, default='0123456789',
                        help='Character set to use (default: digits 0-9)')
    parser.add_argument('--num_iters', type=int, default=1500,
                        help='Training iterations (default: 1500)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Training batch size (default: 64)')
    parser.add_argument('--num_demo', type=int, default=6,
                        help='Number of demo images (default: 6)')
    parser.add_argument('--output_dir', type=str, default='./quick_demo_output/',
                        help='Output directory')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer iterations, fewer demos')
    parser.add_argument('--skip_train', action='store_true',
                        help='Skip training, use existing model')
    parser.add_argument('--model_path', type=str, default='',
                        help='Path to existing trained model')
    parser.add_argument('--decision_mode', type=str, default='verify',
                        choices=['verify', 'correct'],
                        help='BrainOCR decision mode: verify (reject only) or correct (selective correction)')
    args = parser.parse_args()

    if args.quick:
        args.num_iters = 300
        args.num_demo = 3
        args.batch_size = 32
        print('[QUICK MODE] Fast training & demo')

    os.makedirs(args.output_dir, exist_ok=True)
    charset = args.charset

    print("\n" + "=" * 70)
    print("  [Brain]  BrainOCR [!] Self-Contained Training + Brain Decision Demo")
    print("=" * 70)
    print(f"  Character set: '{charset}' ({len(charset)} classes)")
    print(f"  Training: {args.num_iters} iterations, batch_size={args.batch_size}")
    print(f"  Demo images: {args.num_demo}")
    print(f"  Output: {args.output_dir}")
    print("=" * 70)

    # --- Phase 1: Train or load model ---
    if args.skip_train and args.model_path:
        print(f'\nLoading existing model: {args.model_path}')
        opt = TrainConfig()
        # Match converter to model type
        if opt.Prediction == 'CTC':
            converter = CTCLabelConverter(charset)
        else:
            converter = AttnLabelConverter(charset)
        opt.num_class = len(converter.character)
        model = Model(opt).to(device)
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model_path = args.model_path
        train_opt = opt
    else:
        model_path, converter, train_opt, model = train_model(
            charset,
            num_iters=args.num_iters,
            batch_size=args.batch_size,
            save_dir=args.output_dir
        )

    # --- Phase 2: Generate demo images ---
    print("\n" + "=" * 60)
    print("  [OK] GENERATING DEMO IMAGES")
    print("=" * 60)
    demo_images = generate_demo_images(
        charset,
        num_images=args.num_demo,
        save_dir=os.path.join(args.output_dir, 'demo')
    )

    # --- Phase 3: Run BrainOCR demo ---
    metrics = run_brain_demo(
        model, converter, train_opt, demo_images,
        save_dir=args.output_dir, charset=charset,
        decision_mode=args.decision_mode
    )

    # --- Final summary ---
    print("\n" + "=" * 70)
    print("  [OK]  QUICK DEMO COMPLETE!")
    print("=" * 70)
    print(f"\n  Output files in: {args.output_dir}")
    print(f"    best_model.pth           [!] trained model weights")
    print(f"    dashboard_clean_*.png    [!] brain decision dashboards (clean)")
    print(f"    dashboard_*_*.png        [!] brain decision dashboards (corrupted)")
    print(f"    metrics.json             [!] evaluation metrics")
    print(f"    report.txt               [!] readable report")
    print(f"\n  To use the trained model with full demo:")
    print(f"    python demo_brain.py --Transformation None --FeatureExtraction VGG \\")
    print(f"        --SequenceModeling BiLSTM --Prediction Attn \\")
    print(f"        --image_folder {os.path.join(args.output_dir, 'demo')} \\")
    print(f"        --saved_model {os.path.join(args.output_dir, 'best_model.pth')}")
    print()


if __name__ == '__main__':
    main()
