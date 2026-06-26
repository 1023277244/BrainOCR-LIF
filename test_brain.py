"""
BrainOCR Robust Evaluation — Brain-Inspired Decision Module Testing
====================================================================
Evaluates the brain-inspired decision module against the baseline OCR model
across three experiment groups:

  Experiment 1: Clean characters     — prove no degradation
  Experiment 2: Occluded/corrupted   — prove robustness improvement
  Experiment 3: Severely blurred     — prove reject mechanism works

Metrics:
  - Accuracy (%)
  - Robust Accuracy (%)
  - Unknown Rate (%)
  - False Accept Rate (%)
  - Top-k Recovery Rate (%)

Usage:
  python test_brain.py \
      --Transformation TPS --FeatureExtraction ResNet \
      --SequenceModeling BiLSTM --Prediction Attn \
      --eval_data data/evaluation/ \
      --saved_model saved_models/TPS-ResNet-BiLSTM-Attn/best_accuracy.pth \
      --test_corruption
"""

import os
import sys
import time
import string
import argparse
import re
import json
from collections import defaultdict

import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.nn.functional as F
import numpy as np
from nltk.metrics.distance import edit_distance

from utils import CTCLabelConverter, AttnLabelConverter, Averager
from dataset import hierarchical_dataset, AlignCollate
from model import Model
from brain_decision import (
    BrainDecision,
    compute_metrics,
    apply_corruption,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# Evaluation for BrainOCR
# ==============================================================================

def validation_brain(model, brain, criterion, evaluation_loader, converter, opt):
    """
    Validation with brain-inspired decision module.

    Returns metrics for both baseline and brain-enhanced predictions.
    """
    # Baseline metrics
    n_correct_baseline = 0
    # Brain metrics
    n_correct_brain = 0
    total_samples = 0
    total_chars = 0
    n_rejected = 0  # samples with ≥1 [UNKNOWN]
    n_false_accept = 0  # accepted but wrong
    n_false_accept_chars = 0
    n_topk_hit = 0  # ground truth in top-k candidates
    norm_ED_baseline = 0
    norm_ED_brain = 0
    valid_loss_avg = Averager()

    # For detailed analysis
    per_sample_results = []

    for i, (image_tensors, labels) in enumerate(evaluation_loader):
        batch_size = image_tensors.size(0)
        total_samples += batch_size
        image = image_tensors.to(device)

        length_for_pred = torch.IntTensor([opt.batch_max_length] * batch_size).to(device)
        text_for_pred = torch.LongTensor(batch_size, opt.batch_max_length + 1).fill_(0).to(device)
        text_for_loss, length_for_loss = converter.encode(labels, batch_max_length=opt.batch_max_length)

        # --- Forward pass with intermediates ---
        if 'CTC' in opt.Prediction:
            preds, intermediates = model(image, text_for_pred, is_train=False,
                                         return_intermediates=True)

            # Loss
            preds_size = torch.IntTensor([preds.size(1)] * batch_size)
            if opt.baiduCTC:
                cost = criterion(preds.permute(1, 0, 2), text_for_loss, preds_size, length_for_loss) / batch_size
            else:
                cost = criterion(preds.log_softmax(2).permute(1, 0, 2), text_for_loss, preds_size, length_for_loss)

            # Baseline: greedy decode
            if opt.baiduCTC:
                _, preds_index = preds.max(2)
                preds_index = preds_index.view(-1)
            else:
                _, preds_index = preds.max(2)
            preds_str_baseline = converter.decode(preds_index.data, preds_size.data)

            # Brain: use hidden states (no alpha in CTC)
            probs = F.softmax(preds, dim=2)
            hidden_states = intermediates['hidden_states']
            result = brain.decide(hidden_states, probs, alpha_weights=None)
            preds_str_brain = result['output_text']

        else:
            # Attention mode
            preds, intermediates = model(image, text_for_pred, is_train=False,
                                         return_intermediates=True)
            preds = preds[:, :text_for_loss.shape[1] - 1, :]
            target = text_for_loss[:, 1:]
            cost = criterion(preds.contiguous().view(-1, preds.shape[-1]), target.contiguous().view(-1))

            # Baseline
            _, preds_index = preds.max(2)
            preds_str_baseline = converter.decode(preds_index, length_for_pred)
            labels_decoded = converter.decode(text_for_loss[:, 1:], length_for_loss)

            # Brain
            probs = F.softmax(preds, dim=2)
            hidden_states = intermediates['hidden_states']
            # Trim hidden states to match target length
            if hidden_states.size(1) > probs.size(1):
                hidden_states = hidden_states[:, :probs.size(1), :]
            alpha_weights = intermediates['alpha_weights']
            result = brain.decide(hidden_states, probs, alpha_weights)
            preds_str_brain_raw = result['output_text']

            # Trim brain outputs to match target
            preds_str_brain = []
            for s in preds_str_brain_raw:
                s = s[:s.find('[s]')] if '[s]' in s else s
                s = s.replace('[UNKNOWN]', '?')  # Keep unknown marker
                preds_str_brain.append(s)

        valid_loss_avg.add(cost)

        # --- Per-sample comparison ---
        for b in range(batch_size):
            if 'Attn' in opt.Prediction:
                gt = labels_decoded[b] if labels_decoded else labels[b]
                gt = gt[:gt.find('[s]')] if '[s]' in gt else gt
            else:
                gt = labels[b]

            pred_bl = preds_str_baseline[b]
            pred_br = preds_str_brain[b]

            # Baseline accuracy
            if opt.sensitive and opt.data_filtering_off:
                pred_bl_cmp = re.sub(r'[^a-zA-Z0-9]', '', pred_bl.lower())
                gt_cmp = re.sub(r'[^a-zA-Z0-9]', '', gt.lower())
            else:
                pred_bl_cmp = pred_bl
                gt_cmp = gt

            if pred_bl_cmp == gt_cmp:
                n_correct_baseline += 1

            # Brain accuracy (counting [UNKNOWN] as wrong)
            pred_br_clean = pred_br.replace('?', '').replace('[UNKNOWN]', '')
            if opt.sensitive and opt.data_filtering_off:
                pred_br_cmp = re.sub(r'[^a-zA-Z0-9]', '', pred_br_clean.lower())
            else:
                pred_br_cmp = pred_br_clean

            has_unknown = '?' in pred_br or '[UNKNOWN]' in pred_br
            if has_unknown:
                n_rejected += 1

            if pred_br_cmp == gt_cmp:
                n_correct_brain += 1
            elif not has_unknown:
                # Accepted but wrong → false accept
                n_false_accept += 1

            # Normalized Edit Distance
            if len(gt) == 0 or len(pred_bl) == 0:
                norm_ED_baseline += 0
            elif len(gt) > len(pred_bl):
                norm_ED_baseline += 1 - edit_distance(pred_bl, gt) / len(gt)
            else:
                norm_ED_baseline += 1 - edit_distance(pred_bl, gt) / len(pred_bl)

            pred_br_for_ed = pred_br.replace('?', '').replace('[UNKNOWN]', '')
            if len(gt) == 0 or len(pred_br_for_ed) == 0:
                norm_ED_brain += 0
            elif len(gt) > len(pred_br_for_ed):
                norm_ED_brain += 1 - edit_distance(pred_br_for_ed, gt) / len(gt)
            else:
                norm_ED_brain += 1 - edit_distance(pred_br_for_ed, gt) / len(pred_br_for_ed)

            # Top-k recovery & char-level metrics
            reject_flags = result['reject_flags'][b]
            total_chars += reject_flags.numel()
            topk_indices = result['topk_indices'][b]  # [T, K]

            # Get ground truth indices for this sample
            if 'Attn' in opt.Prediction:
                gt_indices = text_for_loss[b, 1:1+reject_flags.numel()]  # skip [GO]
            else:
                gt_indices = text_for_loss[b, :reject_flags.numel()]

            for t in range(min(reject_flags.numel(), len(gt_indices))):
                gt_idx = gt_indices[t].item()
                if gt_idx != 0:  # skip padding
                    if not reject_flags[t]:
                        pred_idx = topk_indices[t, 0].item()
                        if pred_idx != gt_idx:
                            n_false_accept_chars += 1
                    # Top-k recovery
                    topk_list = topk_indices[t].tolist()
                    if gt_idx in topk_list:
                        n_topk_hit += 1

            per_sample_results.append({
                'gt': gt,
                'baseline': pred_bl,
                'brain': pred_br,
                'baseline_correct': pred_bl_cmp == gt_cmp,
                'brain_correct': pred_br_cmp == gt_cmp,
                'rejected': has_unknown,
                'false_accept': (not has_unknown) and (pred_br_cmp != gt_cmp),
            })

    # --- Compute aggregate metrics ---
    accuracy_baseline = n_correct_baseline / total_samples * 100
    accuracy_brain = n_correct_brain / total_samples * 100
    unknown_rate = n_rejected / total_samples * 100
    false_accept_rate = n_false_accept / total_samples * 100
    false_accept_char_rate = n_false_accept_chars / total_chars * 100 if total_chars > 0 else 0
    topk_recovery = n_topk_hit / total_chars * 100 if total_chars > 0 else 0
    norm_ED_baseline = norm_ED_baseline / total_samples
    norm_ED_brain = norm_ED_brain / total_samples

    metrics = {
        'Baseline Accuracy (%)': round(accuracy_baseline, 2),
        'BrainOCR Accuracy (%)': round(accuracy_brain, 2),
        'Unknown Rate (%)': round(unknown_rate, 2),
        'False Accept Rate (%)': round(false_accept_rate, 2),
        'Char-level False Accept (%)': round(false_accept_char_rate, 2),
        'Top-k Recovery Rate (%)': round(topk_recovery, 2),
        'Baseline Norm ED': round(norm_ED_baseline, 4),
        'BrainOCR Norm ED': round(norm_ED_brain, 4),
        'Total Samples': total_samples,
        'Correct Baseline': n_correct_baseline,
        'Correct Brain': n_correct_brain,
        'Rejected': n_rejected,
        'False Accepts': n_false_accept,
    }

    return metrics, per_sample_results


def evaluate_corrupted(model, brain, criterion, evaluation_loader, converter, opt):
    """
    Evaluate on synthetically corrupted images.
    Tests three corruption types at three severity levels.
    """
    corruption_types = ['occlusion', 'noise', 'blur', 'erosion']
    severities = [0.2, 0.4, 0.6]

    all_corruption_results = {}

    for ctype in corruption_types:
        for sev in severities:
            key = f'{ctype}_{sev:.1f}'
            print(f'\n  [{ctype} | severity={sev:.1f}]')

            # Build corrupted dataset
            corrupted_metrics = defaultdict(float)
            corrupted_samples = 0

            for image_tensors, labels in evaluation_loader:
                batch_size = image_tensors.size(0)
                corrupted_imgs = torch.stack([
                    apply_corruption(image_tensors[i], ctype, sev)
                    for i in range(batch_size)
                ])
                image = corrupted_imgs.to(device)

                length_for_pred = torch.IntTensor([opt.batch_max_length] * batch_size).to(device)
                text_for_pred = torch.LongTensor(batch_size, opt.batch_max_length + 1).fill_(0).to(device)
                text_for_loss, length_for_loss = converter.encode(labels, batch_max_length=opt.batch_max_length)

                # Baseline inference
                if 'CTC' in opt.Prediction:
                    preds = model(image, text_for_pred)
                    preds_size = torch.IntTensor([preds.size(1)] * batch_size)
                    _, preds_index = preds.max(2)
                    preds_str_baseline = converter.decode(preds_index.data, preds_size.data)
                    # Brain
                    _, intermediates = model(image, text_for_pred, is_train=False,
                                             return_intermediates=True)
                    probs = F.softmax(preds, dim=2)
                    result = brain.decide(intermediates['hidden_states'], probs, None)
                else:
                    preds, intermediates = model(image, text_for_pred, is_train=False,
                                                 return_intermediates=True)
                    preds = preds[:, :text_for_loss.shape[1] - 1, :]
                    _, preds_index = preds.max(2)
                    preds_str_baseline = converter.decode(preds_index, length_for_pred)
                    labels_decoded = converter.decode(text_for_loss[:, 1:], length_for_loss)

                    probs = F.softmax(preds, dim=2)
                    hidden_states = intermediates['hidden_states']
                    if hidden_states.size(1) > probs.size(1):
                        hidden_states = hidden_states[:, :probs.size(1), :]
                    result = brain.decide(hidden_states, probs, intermediates['alpha_weights'])
                    preds_str_brain_raw = result['output_text']
                    preds_str_brain = []
                    for s in preds_str_brain_raw:
                        s = s[:s.find('[s]')] if '[s]' in s else s
                        s = s.replace('[UNKNOWN]', '?')
                        preds_str_brain.append(s)

                for b in range(batch_size):
                    if 'Attn' in opt.Prediction:
                        gt = labels_decoded[b]
                        gt = gt[:gt.find('[s]')] if '[s]' in gt else gt
                    else:
                        gt = labels[b]

                    pred_bl = preds_str_baseline[b]
                    has_unknown = '?' in result['output_text'][b] or '[UNKNOWN]' in result['output_text'][b]
                    pred_br_clean = result['output_text'][b].replace('?', '').replace('[UNKNOWN]', '')

                    corrupted_samples += 1
                    if pred_bl == gt:
                        corrupted_metrics['baseline_correct'] += 1
                    if pred_br_clean == gt:
                        corrupted_metrics['brain_correct'] += 1
                    if has_unknown:
                        corrupted_metrics['rejected'] += 1
                    if (not has_unknown) and (pred_br_clean != gt):
                        corrupted_metrics['false_accept'] += 1

                    # Top-k: check if gt char is in top-k
                    reject_flags = result['reject_flags'][b]
                    topk_indices = result['topk_indices'][b]
                    if 'Attn' in opt.Prediction:
                        gt_indices = text_for_loss[b, 1:1+reject_flags.numel()]
                    else:
                        gt_indices = text_for_loss[b, :reject_flags.numel()]
                    for t in range(min(reject_flags.numel(), len(gt_indices))):
                        gt_idx = gt_indices[t].item()
                        if gt_idx != 0 and gt_idx in topk_indices[t].tolist():
                            corrupted_metrics['topk_hit'] += 1
                        if gt_idx != 0:
                            corrupted_metrics['total_chars'] += 1

            # Aggregate
            cs = corrupted_samples
            results = {
                'Baseline Accuracy (%)': round(corrupted_metrics['baseline_correct'] / cs * 100, 2) if cs > 0 else 0,
                'Robust Accuracy (%)': round(corrupted_metrics['brain_correct'] / cs * 100, 2) if cs > 0 else 0,
                'Unknown Rate (%)': round(corrupted_metrics['rejected'] / cs * 100, 2) if cs > 0 else 0,
                'False Accept Rate (%)': round(corrupted_metrics['false_accept'] / cs * 100, 2) if cs > 0 else 0,
                'Top-k Recovery (%)': round(corrupted_metrics['topk_hit'] / corrupted_metrics['total_chars'] * 100, 2) if corrupted_metrics['total_chars'] > 0 else 0,
            }
            all_corruption_results[key] = results

            print(f'    Baseline Acc: {results["Baseline Accuracy (%)"]}%')
            print(f'    Robust Acc:   {results["Robust Accuracy (%)"]}%')
            print(f'    Unknown Rate: {results["Unknown Rate (%)"]}%')
            print(f'    False Accept: {results["False Accept Rate (%)"]}%')
            print(f'    Top-k Recov:  {results["Top-k Recovery (%)"]}%')

    return all_corruption_results


# ==============================================================================
# Main
# ==============================================================================

def test_brain(opt):
    print("=" * 80)
    print("  🧠  BrainOCR Robust Evaluation")
    print("=" * 80)

    # --- Model configuration ---
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character)
    else:
        converter = AttnLabelConverter(opt.character)
    opt.num_class = len(converter.character)

    if opt.rgb:
        opt.input_channel = 3

    model = Model(opt)
    print(f'Model: {opt.Transformation}-{opt.FeatureExtraction}-{opt.SequenceModeling}-{opt.Prediction}')
    model = torch.nn.DataParallel(model).to(device)

    # Load model
    print(f'Loading: {opt.saved_model}')
    model.load_state_dict(torch.load(opt.saved_model, map_location=device))
    opt.exp_name = '_'.join(opt.saved_model.split('/')[1:])

    # --- Brain Decision Module ---
    brain = BrainDecision(model, converter, opt)
    brain.set_thresholds(conf=opt.threshold_conf, margin=opt.threshold_margin, proto=opt.threshold_proto)
    brain.set_fusion_weights(w_prob=opt.w_prob, w_proto=opt.w_proto, w_attn=opt.w_attn)

    print(f'Thresholds: conf={brain.threshold_conf}, margin={brain.threshold_margin}, proto={brain.threshold_proto}')
    print(f'Fusion: w_prob={brain.w_prob}, w_proto={brain.w_proto}, w_attn={brain.w_attn}')

    # --- Results directory ---
    os.makedirs(f'./result/{opt.exp_name}', exist_ok=True)

    # --- Loss ---
    if 'CTC' in opt.Prediction:
        criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)

    # --- Load evaluation data ---
    AlignCollate_eval = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
    eval_data, eval_data_log = hierarchical_dataset(root=opt.eval_data, opt=opt)

    # Limit eval size if specified
    if opt.max_eval_samples > 0:
        indices = list(range(min(opt.max_eval_samples, len(eval_data))))
        from torch.utils.data import Subset
        eval_data = Subset(eval_data, indices)

    evaluation_loader = torch.utils.data.DataLoader(
        eval_data, batch_size=opt.batch_size,
        shuffle=False,
        num_workers=int(opt.workers),
        collate_fn=AlignCollate_eval, pin_memory=True)

    print(f'\nEvaluation dataset: {len(eval_data)} samples')

    # =====================================================================
    # EXPERIMENT 1: Clean Character Evaluation
    # =====================================================================
    print("\n" + "=" * 80)
    print("  📋  EXPERIMENT 1: CLEAN CHARACTER EVALUATION")
    print("=" * 80)

    model.eval()
    with torch.no_grad():
        metrics_clean, samples_clean = validation_brain(
            model, brain, criterion, evaluation_loader, converter, opt)

    print(f'\n  {"Metric":30s} | {"Value":>10s}')
    print(f'  {"-"*30} | {"-"*10}')
    for k, v in metrics_clean.items():
        if isinstance(v, float):
            print(f'  {k:30s} | {v:10.2f}')
        else:
            print(f'  {k:30s} | {v:10d}')

    # Key insight: error reduction
    baseline_errors = metrics_clean['Total Samples'] - metrics_clean['Correct Baseline']
    brain_errors = metrics_clean['Total Samples'] - metrics_clean['Correct Brain']
    error_reduction = (baseline_errors - brain_errors) / baseline_errors * 100 if baseline_errors > 0 else 0

    print(f'\n  📊  Error Analysis:')
    print(f'    Baseline errors:  {baseline_errors}/{metrics_clean["Total Samples"]}')
    print(f'    BrainOCR errors:  {brain_errors}/{metrics_clean["Total Samples"]}')
    print(f'    Of which rejected: {metrics_clean["Rejected"]}')
    print(f'    Error reduction:   {error_reduction:.1f}%')

    # =====================================================================
    # EXPERIMENT 2 & 3: Corrupted Evaluation
    # =====================================================================
    if opt.test_corruption:
        print("\n" + "=" * 80)
        print("  🔨  EXPERIMENT 2 & 3: CORRUPTED CHARACTER EVALUATION")
        print("=" * 80)

        corruption_results = evaluate_corrupted(
            model, brain, criterion, evaluation_loader, converter, opt)

        # Print summary table
        print(f'\n  {"Corruption":20s} | {"BaseAcc":>8s} | {"RobustAcc":>9s} | {"Unknown%":>8s} | {"FalseAcc":>8s} | {"TopKRec":>8s}')
        print(f'  {"-"*20} | {"-"*8} | {"-"*9} | {"-"*8} | {"-"*8} | {"-"*8}')
        for key, res in corruption_results.items():
            print(f'  {key:20s} | {res["Baseline Accuracy (%)"]:8.2f} | {res["Robust Accuracy (%)"]:9.2f} | {res["Unknown Rate (%)"]:8.2f} | {res["False Accept Rate (%)"]:8.2f} | {res["Top-k Recovery (%)"]:8.2f}')

        # Average across corruption
        avg_baseline = np.mean([r['Baseline Accuracy (%)'] for r in corruption_results.values()])
        avg_robust = np.mean([r['Robust Accuracy (%)'] for r in corruption_results.values()])
        avg_unknown = np.mean([r['Unknown Rate (%)'] for r in corruption_results.values()])
        avg_false = np.mean([r['False Accept Rate (%)'] for r in corruption_results.values()])
        avg_topk = np.mean([r['Top-k Recovery (%)'] for r in corruption_results.values()])

        print(f'\n  📊  Average across all corruptions:')
        print(f'    Baseline Accuracy:    {avg_baseline:.2f}%')
        print(f'    Robust Accuracy:      {avg_robust:.2f}%')
        print(f'    Unknown Rate:         {avg_unknown:.2f}%')
        print(f'    False Accept Rate:    {avg_false:.2f}%')
        print(f'    Top-k Recovery Rate:  {avg_topk:.2f}%')

    # =====================================================================
    # Save Results
    # =====================================================================
    results_summary = {
        'model': opt.exp_name,
        'thresholds': {
            'conf': brain.threshold_conf,
            'margin': brain.threshold_margin,
            'proto': brain.threshold_proto,
        },
        'fusion_weights': {
            'w_prob': brain.w_prob,
            'w_proto': brain.w_proto,
            'w_attn': brain.w_attn,
        },
        'clean_metrics': {k: v for k, v in metrics_clean.items() if not isinstance(v, (list, dict))},
        'error_analysis': {
            'baseline_errors': baseline_errors,
            'brain_errors': brain_errors,
            'error_reduction_pct': round(error_reduction, 2),
        },
    }
    if opt.test_corruption:
        results_summary['corruption_metrics'] = corruption_results
        results_summary['corruption_averages'] = {
            'baseline_accuracy': round(avg_baseline, 2),
            'robust_accuracy': round(avg_robust, 2),
            'unknown_rate': round(avg_unknown, 2),
            'false_accept_rate': round(avg_false, 2),
            'topk_recovery': round(avg_topk, 2),
        }

    result_path = f'./result/{opt.exp_name}/brain_evaluation.json'
    with open(result_path, 'w') as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)

    print(f'\n✅ Results saved to {result_path}')

    # Also save a readable report
    report_path = f'./result/{opt.exp_name}/brain_evaluation_report.txt'
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("  BrainOCR Robust Evaluation Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {opt.exp_name}\n")
        f.write(f"Thresholds: conf={brain.threshold_conf}, margin={brain.threshold_margin}, proto={brain.threshold_proto}\n")
        f.write(f"Fusion: w_prob={brain.w_prob}, w_proto={brain.w_proto}, w_attn={brain.w_attn}\n\n")

        f.write("--- Clean Evaluation ---\n")
        for k, v in metrics_clean.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\n  Error Reduction: {error_reduction:.1f}%\n")

        if opt.test_corruption:
            f.write("\n--- Corruption Evaluation Averages ---\n")
            f.write(f"  Baseline Accuracy:    {avg_baseline:.2f}%\n")
            f.write(f"  Robust Accuracy:      {avg_robust:.2f}%\n")
            f.write(f"  Unknown Rate:         {avg_unknown:.2f}%\n")
            f.write(f"  False Accept Rate:    {avg_false:.2f}%\n")
            f.write(f"  Top-k Recovery Rate:  {avg_topk:.2f}%\n")

    print(f'✅ Report saved to {report_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BrainOCR Robust Evaluation')
    parser.add_argument('--eval_data', required=True, help='path to evaluation dataset')
    parser.add_argument('--workers', type=int, help='number of data loading workers', default=4)
    parser.add_argument('--batch_size', type=int, default=192, help='input batch size')
    parser.add_argument('--saved_model', required=True, help='path to pretrained model')
    parser.add_argument('--max_eval_samples', type=int, default=0,
                        help='max eval samples (0 = all)')
    """ Data processing """
    parser.add_argument('--batch_max_length', type=int, default=25)
    parser.add_argument('--imgH', type=int, default=32)
    parser.add_argument('--imgW', type=int, default=100)
    parser.add_argument('--rgb', action='store_true')
    parser.add_argument('--character', type=str,
                        default='0123456789abcdefghijklmnopqrstuvwxyz')
    parser.add_argument('--sensitive', action='store_true')
    parser.add_argument('--PAD', action='store_true')
    parser.add_argument('--data_filtering_off', action='store_true')
    parser.add_argument('--baiduCTC', action='store_true')
    """ Model Architecture """
    parser.add_argument('--Transformation', type=str, required=True)
    parser.add_argument('--FeatureExtraction', type=str, required=True)
    parser.add_argument('--SequenceModeling', type=str, required=True)
    parser.add_argument('--Prediction', type=str, required=True)
    parser.add_argument('--num_fiducial', type=int, default=20)
    parser.add_argument('--input_channel', type=int, default=1)
    parser.add_argument('--output_channel', type=int, default=512)
    parser.add_argument('--hidden_size', type=int, default=256)
    """ Brain Decision """
    parser.add_argument('--threshold_conf', type=float, default=0.55)
    parser.add_argument('--threshold_margin', type=float, default=0.08)
    parser.add_argument('--threshold_proto', type=float, default=0.3)
    parser.add_argument('--w_prob', type=float, default=0.5)
    parser.add_argument('--w_proto', type=float, default=0.3)
    parser.add_argument('--w_attn', type=float, default=0.2)
    """ Options """
    parser.add_argument('--test_corruption', action='store_true',
                        help='evaluate on corrupted images')

    opt = parser.parse_args()

    if opt.sensitive:
        opt.character = string.printable[:-6]

    cudnn.benchmark = True
    cudnn.deterministic = True
    opt.num_gpu = torch.cuda.device_count()

    test_brain(opt)
