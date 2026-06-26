"""
BrainOCR Demo — Brain-Inspired Decision Module Demonstration
=============================================================
Demonstrates the four brain-inspired mechanisms on top of the
deep-text-recognition-benchmark OCR model:

  1. Prototype Memory     — per-class similarity from classifier weights
  2. Attention Decision   — attention quality scoring
  3. Candidate Competition — Top-k multi-source fusion
  4. Reject Mechanism     — [UNKNOWN] output when uncertain

Usage:
  python demo_brain.py \
      --Transformation TPS --FeatureExtraction ResNet \
      --SequenceModeling BiLSTM --Prediction Attn \
      --image_folder demo_image/ \
      --saved_model saved_models/TPS-ResNet-BiLSTM-Attn/best_accuracy.pth

Output:
  - Brain Decision Dashboard (text + matplotlib figure)
  - Comparison: Baseline vs Brain-enhanced predictions
"""

import os
import sys
import string
import argparse
import json
from collections import defaultdict

import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.nn.functional as F
import numpy as np

from utils import CTCLabelConverter, AttnLabelConverter
from dataset import RawDataset, AlignCollate
from model import Model
from brain_decision import (
    BrainDecision,
    format_decision_dashboard,
    plot_decision_dashboard_matplotlib,
    compute_metrics,
    apply_corruption,
    create_corrupted_dataset,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# Helpers
# ==============================================================================

def print_banner():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║          🧠  BrainOCR — Brain-Inspired Decision OCR         ║
    ║                                                              ║
    ║  Prototype Memory + Attention + Competition + Reject         ║
    ╚══════════════════════════════════════════════════════════════╝
    """)


def run_baseline_inference(model, image, text_for_pred, length_for_pred, opt):
    """Standard greedy decoding (baseline)."""
    model.eval()
    with torch.no_grad():
        if 'CTC' in opt.Prediction:
            preds = model(image, text_for_pred)
            preds_size = torch.IntTensor([preds.size(1)] * image.size(0))
            _, preds_index = preds.max(2)
        else:
            preds = model(image, text_for_pred, is_train=False)
            _, preds_index = preds.max(2)

    return preds, preds_index


def run_brain_inference(model, brain, image, text_for_pred, length_for_pred, opt):
    """Brain-enhanced inference with intermediate states."""
    model.eval()
    with torch.no_grad():
        if 'CTC' in opt.Prediction:
            # CTC mode: use prototype similarity only (no attention)
            preds, intermediates = model(image, text_for_pred, is_train=False,
                                         return_intermediates=True)
            batch_size = image.size(0)

            # For CTC, get hidden states and probabilities
            if opt.baiduCTC:
                _, preds_index = preds.max(2)
            else:
                _, preds_index = preds.max(2)

            probs = F.softmax(preds, dim=2)  # [B, T, C]
            hidden_states = intermediates['hidden_states']  # [B, T, D]
            alpha_weights = None

        else:
            # Attention mode: full brain decision
            preds, intermediates = model(image, text_for_pred, is_train=False,
                                         return_intermediates=True)
            batch_size = image.size(0)

            probs = F.softmax(preds, dim=2)  # [B, T, C]
            hidden_states = intermediates['hidden_states']  # [B, T, D]
            alpha_weights = intermediates['alpha_weights']  # list of [B, T_enc]

        # Run brain decision
        result = brain.decide(hidden_states, probs, alpha_weights)

    return preds, result


def compare_baseline_vs_brain(converter, preds_baseline, preds_index_baseline,
                               result_brain, labels, opt):
    """Print side-by-side comparison of baseline vs brain decisions."""
    print("\n" + "=" * 80)
    print("  📊  BASELINE  vs  BRAIN-ENHANCED  COMPARISON")
    print("=" * 80)

    batch_size = preds_baseline.size(0)

    for b in range(batch_size):
        # Baseline prediction
        if 'Attn' in opt.Prediction:
            pred_baseline_str = converter.decode(preds_index_baseline, torch.IntTensor([opt.batch_max_length]))[b]
            pred_baseline_str = pred_baseline_str[:pred_baseline_str.find('[s]')] if '[s]' in pred_baseline_str else pred_baseline_str
        else:
            preds_size = torch.IntTensor([preds_baseline.size(1)])
            pred_baseline_str = converter.decode(preds_index_baseline, preds_size)[b]

        # Brain prediction
        pred_brain_str = result_brain['output_text'][b]
        is_rejected = '[UNKNOWN]' in pred_brain_str

        # Confidence from brain
        scores = result_brain['winner_scores'][b].cpu().numpy()
        avg_conf = scores.mean()

        status = '🔴 REJECTED' if is_rejected else '🟢 ACCEPTED'

        print(f"\n  Sample {b+1}:")
        print(f"    Ground Truth:     '{labels[b] if b < len(labels) else 'N/A'}'")
        print(f"    Baseline (Top-1): '{pred_baseline_str}'")
        print(f"    BrainOCR:         '{pred_brain_str}'  [{status}]  conf={avg_conf:.3f}")

        # Show reject reasons if any
        if is_rejected:
            print(f"    Reject reasons:   {result_brain['reject_reasons'][b]}")


def demo_brain(opt):
    """Main demo with brain-inspired decision."""
    print_banner()

    # --- Model configuration ---
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character)
    else:
        converter = AttnLabelConverter(opt.character)
    opt.num_class = len(converter.character)

    if opt.rgb:
        opt.input_channel = 3

    model = Model(opt)
    print(f'Model config: {opt.Transformation}-{opt.FeatureExtraction}-{opt.SequenceModeling}-{opt.Prediction}')
    model = torch.nn.DataParallel(model).to(device)

    # Load pretrained model
    print(f'Loading pretrained model: {opt.saved_model}')
    model.load_state_dict(torch.load(opt.saved_model, map_location=device))

    # --- Initialize Brain Decision Module ---
    brain = BrainDecision(model, converter, opt)
    if hasattr(opt, 'threshold_conf'):
        brain.set_thresholds(conf=opt.threshold_conf, margin=opt.threshold_margin, proto=opt.threshold_proto)
    if hasattr(opt, 'w_prob'):
        brain.set_fusion_weights(w_prob=opt.w_prob, w_proto=opt.w_proto, w_attn=opt.w_attn)

    print(f'Brain Decision thresholds: conf={brain.threshold_conf}, margin={brain.threshold_margin}, proto={brain.threshold_proto}')
    print(f'Fusion weights: w_prob={brain.w_prob}, w_proto={brain.w_proto}, w_attn={brain.w_attn}')

    # --- Prepare data ---
    AlignCollate_demo = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
    demo_data = RawDataset(root=opt.image_folder, opt=opt)
    demo_loader = torch.utils.data.DataLoader(
        demo_data, batch_size=opt.batch_size,
        shuffle=False,
        num_workers=int(opt.workers),
        collate_fn=AlignCollate_demo, pin_memory=True)

    print(f'\nLoaded {len(demo_data)} images from {opt.image_folder}')

    # --- Results storage ---
    all_results = []

    # --- Inference ---
    for batch_idx, (image_tensors, image_path_list) in enumerate(demo_loader):
        batch_size = image_tensors.size(0)
        image = image_tensors.to(device)

        # For max length prediction
        length_for_pred = torch.IntTensor([opt.batch_max_length] * batch_size).to(device)
        text_for_pred = torch.LongTensor(batch_size, opt.batch_max_length + 1).fill_(0).to(device)

        # ---- CLEAN IMAGE INFERENCE ----
        print(f"\n{'='*60}")
        print(f"  🖼️   CLEAN IMAGE INFERENCE  (Batch {batch_idx+1})")
        print(f"{'='*60}")

        # Baseline
        preds_baseline, preds_index_baseline = run_baseline_inference(
            model, image, text_for_pred, length_for_pred, opt)

        # Brain-enhanced
        preds_brain, result_brain = run_brain_inference(
            model, brain, image, text_for_pred, length_for_pred, opt)

        # Print brain dashboard for each sample
        for idx in range(batch_size):
            img_path = image_path_list[idx]
            img_name = os.path.basename(img_path)
            output = result_brain['output_text'][idx]
            winner_scores = result_brain['winner_scores'][idx]
            avg_conf = winner_scores.mean().item()
            n_rejected = result_brain['reject_flags'][idx].sum().item()
            total_chars = result_brain['reject_flags'][idx].numel()

            print(f"\n  ┌─ {img_name}")
            print(f"  ├─ Output:  '{output}'")
            print(f"  ├─ Avg Confidence: {avg_conf:.4f}")
            print(f"  ├─ Rejected: {n_rejected}/{total_chars} chars")
            if n_rejected > 0:
                reasons_flat = [r for r in result_brain['reject_reasons'][idx] if r != 'accepted']
                print(f"  └─ Reasons: {reasons_flat}")

            # Text dashboard
            if opt.verbose:
                dashboard = format_decision_dashboard(result_brain, sample_idx=idx, converter=converter)
                print(dashboard)

            # Matplotlib dashboard
            if opt.save_fig:
                os.makedirs(opt.fig_dir, exist_ok=True)
                from dataset import tensor2im
                img_np = tensor2im(image_tensors[idx])
                save_path = os.path.join(opt.fig_dir, f'dashboard_{os.path.splitext(img_name)[0]}.png')
                plot_decision_dashboard_matplotlib(
                    result_brain, img_np, sample_idx=idx,
                    converter=converter, save_path=save_path)

            all_results.append({
                'image': img_name,
                'output': output,
                'avg_confidence': avg_conf,
                'n_rejected': n_rejected,
                'total_chars': total_chars,
                'reject_reasons': result_brain['reject_reasons'][idx],
            })

        # ---- CORRUPTED IMAGE INFERENCE (if enabled) ----
        if opt.test_corruption:
            print(f"\n{'='*60}")
            print(f"  🔨  CORRUPTED IMAGE INFERENCE")
            print(f"{'='*60}")

            corruption_types = ['occlusion', 'noise', 'blur', 'erosion']
            severities = [0.2, 0.4, 0.6]

            for ctype in corruption_types:
                for sev in severities:
                    corrupted_images = []
                    for i in range(batch_size):
                        corr_img = apply_corruption(image_tensors[i], ctype, sev)
                        corrupted_images.append(corr_img)
                    corr_batch = torch.stack(corrupted_images).to(device)

                    # Brain inference on corrupted
                    _, result_corr = run_brain_inference(
                        model, brain, corr_batch, text_for_pred, length_for_pred, opt)

                    for idx in range(min(batch_size, 3)):  # Show first 3
                        output = result_corr['output_text'][idx]
                        n_rej = result_corr['reject_flags'][idx].sum().item()
                        total_c = result_corr['reject_flags'][idx].numel()

                        print(f"  [{ctype}-{sev:.1f}] img={image_path_list[idx].split('/')[-1]}: "
                              f"output='{output}' | rejected={n_rej}/{total_c}")

    # ---- SUMMARY ----
    print(f"\n{'='*80}")
    print(f"  📋  SUMMARY")
    print(f"{'='*80}")
    total = len(all_results)
    rejected = sum(1 for r in all_results if r['n_rejected'] > 0)
    print(f"  Total images:        {total}")
    print(f"  Rejected (≥1 char):  {rejected} ({rejected/total*100:.1f}%)" if total > 0 else "")
    print(f"  Clean accepted:      {total - rejected} ({(total-rejected)/total*100:.1f}%)" if total > 0 else "")

    # Save summary
    if opt.save_fig:
        summary_path = os.path.join(opt.fig_dir, 'summary.json')
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n  Summary saved to {summary_path}")

    print(f"\n{'='*80}")
    print(f"  ✅ BrainOCR Demo Complete")
    print(f"{'='*80}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BrainOCR — Brain-Inspired Decision Demo')
    parser.add_argument('--image_folder', required=True, help='path to image folder')
    parser.add_argument('--workers', type=int, help='number of data loading workers', default=4)
    parser.add_argument('--batch_size', type=int, default=192, help='input batch size')
    parser.add_argument('--saved_model', required=True, help='path to pretrained model')
    """ Data processing """
    parser.add_argument('--batch_max_length', type=int, default=25, help='maximum-label-length')
    parser.add_argument('--imgH', type=int, default=32, help='input image height')
    parser.add_argument('--imgW', type=int, default=100, help='input image width')
    parser.add_argument('--rgb', action='store_true', help='use rgb input')
    parser.add_argument('--character', type=str,
                        default='0123456789abcdefghijklmnopqrstuvwxyz',
                        help='character label')
    parser.add_argument('--sensitive', action='store_true', help='case sensitive')
    parser.add_argument('--PAD', action='store_true', help='keep ratio with pad')
    """ Model Architecture """
    parser.add_argument('--Transformation', type=str, required=True)
    parser.add_argument('--FeatureExtraction', type=str, required=True)
    parser.add_argument('--SequenceModeling', type=str, required=True)
    parser.add_argument('--Prediction', type=str, required=True)
    parser.add_argument('--num_fiducial', type=int, default=20)
    parser.add_argument('--input_channel', type=int, default=1)
    parser.add_argument('--output_channel', type=int, default=512)
    parser.add_argument('--hidden_size', type=int, default=256)
    """ Brain Decision parameters """
    parser.add_argument('--threshold_conf', type=float, default=0.55,
                        help='minimum confidence to accept')
    parser.add_argument('--threshold_margin', type=float, default=0.08,
                        help='minimum winner-runner gap to accept')
    parser.add_argument('--threshold_proto', type=float, default=0.3,
                        help='minimum prototype similarity to accept')
    parser.add_argument('--w_prob', type=float, default=0.5,
                        help='weight for model probability in fusion')
    parser.add_argument('--w_proto', type=float, default=0.3,
                        help='weight for prototype similarity in fusion')
    parser.add_argument('--w_attn', type=float, default=0.2,
                        help='weight for attention score in fusion')
    parser.add_argument('--top_k', type=int, default=5,
                        help='number of top candidates to consider')
    """ Output options """
    parser.add_argument('--verbose', action='store_true', help='print full dashboards')
    parser.add_argument('--save_fig', action='store_true', help='save dashboard figures')
    parser.add_argument('--fig_dir', type=str, default='./brain_results/',
                        help='directory to save figures')
    parser.add_argument('--test_corruption', action='store_true',
                        help='also test on corrupted images')

    opt = parser.parse_args()

    if opt.sensitive:
        opt.character = string.printable[:-6]

    cudnn.benchmark = True
    cudnn.deterministic = True
    opt.num_gpu = torch.cuda.device_count()

    demo_brain(opt)
