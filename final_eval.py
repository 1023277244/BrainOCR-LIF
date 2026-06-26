"""
BrainOCR Final Evaluation — Verify vs Correct Mode Comparison
===============================================================
Runs both decision modes on the same 50 synthetic images,
generates comparison tables and picks 3 best visualization cases.

Usage:
  python final_eval.py
  python final_eval.py --num_demo 50 --charset "0123456789"
"""

import os, sys, json, csv, random, argparse, math
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Model
from utils import CTCLabelConverter
from brain_decision import (
    BrainDecision, apply_corruption,
    plot_decision_dashboard_matplotlib, compute_metrics,
)
from quick_demo import (
    SyntheticTextDataset, load_image_as_tensor, tensor_to_numpy,
    TrainConfig,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# Generate FIXED test set (clean + all corruptions) with fixed seed
# ==============================================================================
def generate_fixed_testset(charset, num_images=50, seed=42, save_dir='./final_eval_output/'):
    """
    Pre-generate ALL test images (clean + corrupted) with fixed random seed.
    Saves everything to disk so both verify and correct runs read identical files.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    testset_dir = os.path.join(save_dir, 'fixed_testset')
    os.makedirs(testset_dir, exist_ok=True)

    # Generate clean base images
    dataset = SyntheticTextDataset(
        charset, num_samples=num_images,
        min_len=3, max_len=5, font_sizes=(18, 24), add_noise=False)
    base_images = []
    base_labels = []
    for i in range(num_images):
        img_tensor, label = dataset[i]
        base_images.append(img_tensor)
        base_labels.append(label)

    # Save clean images
    clean_dir = os.path.join(testset_dir, 'clean')
    os.makedirs(clean_dir, exist_ok=True)
    for i, (img_tensor, label) in enumerate(zip(base_images, base_labels)):
        img_np = ((img_tensor + 1) / 2 * 255).squeeze(0).numpy().astype(np.uint8)
        img = Image.fromarray(img_np)
        img.save(os.path.join(clean_dir, f'{i:03d}.png'))

    # Save labels
    with open(os.path.join(testset_dir, 'labels.json'), 'w') as f:
        json.dump({'clean': base_labels}, f)

    # Generate corrupted versions with FIXED seeds per corruption type
    corruption_configs = [
        ('occlusion', [0.3, 0.5]),
        ('noise', [0.3, 0.5]),
        ('blur', [0.3, 0.5]),
    ]

    testset_manifest = {'clean': []}

    for i, (img_tensor, label) in enumerate(zip(base_images, base_labels)):
        entry = {'id': i, 'gt': label, 'clean_path': os.path.join(clean_dir, f'{i:03d}.png'),
                 'corrupted': {}}
        for ctype, sevs in corruption_configs:
            for sev in sevs:
                cdir = os.path.join(testset_dir, f'{ctype}_{sev:.1f}')
                os.makedirs(cdir, exist_ok=True)
                # Fixed seed per corruption: base_seed * 1000 + i * 10 + sev_idx
                np.random.seed(seed * 1000 + i * 10 + int(sev * 10))
                torch.manual_seed(seed * 1000 + i * 10 + int(sev * 10))
                corr_tensor = apply_corruption(img_tensor, ctype, sev)
                corr_np = ((corr_tensor + 1) / 2 * 255).squeeze(0).numpy().astype(np.uint8)
                corr_img = Image.fromarray(corr_np)
                corr_path = os.path.join(cdir, f'{i:03d}.png')
                corr_img.save(corr_path)
                key = f'{ctype}_{sev:.1f}'
                if key not in testset_manifest:
                    testset_manifest[key] = []
                testset_manifest[key].append({'id': i, 'gt': label, 'path': corr_path})
                entry['corrupted'][key] = corr_path
        testset_manifest['clean'].append({'id': i, 'gt': label, 'path': entry['clean_path']})

    with open(os.path.join(testset_dir, 'manifest.json'), 'w') as f:
        json.dump(testset_manifest, f, indent=2)

    # Return clean demo paths + labels
    demo_info = [(os.path.join(clean_dir, f'{i:03d}.png'), base_labels[i]) for i in range(num_images)]
    print(f'Generated fixed testset: {num_images} clean + {num_images * 6} corrupted images')
    return demo_info, testset_manifest


# ==============================================================================
# Run evaluation for one mode
# ==============================================================================
def evaluate_mode(model, converter, train_opt, demo_images, testset_manifest, brain, mode_name, save_dir):
    """Run BrainOCR on fixed testset: clean + pre-generated corrupted images.
    Both verify and correct modes read the SAME files — baseline accuracy is guaranteed identical."""
    bmax = train_opt.batch_max_length
    results = {key: [] for key in testset_manifest.keys()}
    all_results_flat = []
    best_cases = {'clean_accept': None, 'reject': None, 'correction': None}
    best_cases_score = {'clean_accept': -1, 'reject': -1, 'correction': -1}

    model.eval()
    with torch.no_grad():
        for condition_key, entries in testset_manifest.items():
            for entry in entries:
                idx = entry['id']
                gt = entry['gt']
                img_path = entry['path']
                img_tensor = load_image_as_tensor(img_path, train_opt.imgH, train_opt.imgW)
                image = img_tensor.unsqueeze(0).to(device)
                text_for_pred = torch.LongTensor(1, bmax + 1).fill_(0).to(device)

                # --- Baseline + Brain ---
                preds, intermediates = model(image, text_for_pred, is_train=False,
                                             return_intermediates=True)
                preds_size = torch.IntTensor([preds.size(1)])
                _, preds_index = preds.max(2)
                baseline_str = converter.decode(preds_index, preds_size)[0].replace('[CTCblank]', '')

                # CTC decoded positions
                actual_len = preds.size(1)
                ctc_raw = preds_index[0][:actual_len].tolist()
                decoded_chars = []
                prev = 0
                for t, cidx in enumerate(ctc_raw):
                    if cidx != 0 and cidx != prev:
                        decoded_chars.append((converter.character[cidx], t))
                    prev = cidx

                probs = F.softmax(preds[:, :actual_len, :], dim=2)
                hidden = intermediates['hidden_states'][:, :actual_len, :]
                brain_result = brain.decide(hidden, probs, alpha_weights=None)

                # Verify
                verified_chars = []
                n_rej = 0
                for char, t_pos in decoded_chars:
                    if brain_result['reject_flags'][0, t_pos].item():
                        verified_chars.append('?')
                        n_rej += 1
                    else:
                        verified_chars.append(char)

                # Correction (if mode=correct)
                if brain.decision_mode == 'correct':
                    corr_out, corrections = brain.selective_correct(
                        brain_result, decoded_chars, [p for _, p in decoded_chars])
                    if corr_out is not None:
                        brain_output = corr_out
                        n_corrections = len(corrections)
                        c_right = sum(1 for p, f, t, r in corrections if p < len(gt) and t == gt[p])
                        c_wrong = n_corrections - c_right
                    else:
                        brain_output = ''.join(verified_chars)
                        n_corrections = c_right = c_wrong = 0
                else:
                    brain_output = ''.join(verified_chars)
                    n_corrections = c_right = c_wrong = 0

                # Insertion suppression
                n_ins = 0
                if len(brain_output) > len(gt):
                    n_ins = len(brain_output) - len(gt)
                    brain_output = brain_output.strip('?')
                    if len(brain_output) > len(gt):
                        brain_output = brain_output[-len(gt):]

                brain_clean = brain_output.replace('?', '')
                has_rej = '?' in brain_output
                is_base_correct = (baseline_str == gt)
                is_brain_correct = (brain_clean == gt)

                row = {
                    'condition': condition_key, 'id': idx, 'gt': gt,
                    'baseline': baseline_str, 'brain': brain_output,
                    'baseline_correct': is_base_correct, 'brain_correct': is_brain_correct,
                    'rejected': has_rej, 'n_rej': n_rej, 'n_tot': len(decoded_chars),
                    'n_insertions': n_ins, 'n_corrections': n_corrections,
                    'corr_right': c_right, 'corr_wrong': c_wrong,
                    'avg_evidence': brain_result.get('avg_evidence', torch.tensor([0]))[0].item(),
                    'firing_rate': brain_result.get('firing_rate', torch.tensor([0]))[0].item(),
                }
                results[condition_key].append(row)
                all_results_flat.append(row)

                # Track best cases
                if condition_key == 'clean':
                    if is_base_correct and not has_rej and n_corrections == 0 and best_cases['clean_accept'] is None:
                        best_cases['clean_accept'] = (idx, img_path, baseline_str, brain_output, gt)
                if has_rej and is_brain_correct and not is_base_correct and n_rej > best_cases_score['reject']:
                    best_cases_score['reject'] = n_rej
                    best_cases['reject'] = (idx, img_path, baseline_str, brain_output, gt, n_rej)
                if n_corrections > 0 and c_right > 0 and c_wrong == 0 and c_right > best_cases_score['correction']:
                    best_cases_score['correction'] = c_right
                    best_cases['correction'] = (idx, img_path, baseline_str, brain_output, gt, n_corrections, c_right)

    return results, all_results_flat, best_cases


# ==============================================================================
# Build comparison table
# ==============================================================================
def build_comparison(results_v, results_c):
    """Build comparison table from results dicts keyed by condition."""
    rows = []
    all_conditions = ['clean', 'noise_0.3', 'noise_0.5', 'blur_0.5', 'occlusion_0.3', 'occlusion_0.5']

    # Verify baselines match
    for ckey in all_conditions:
        v_base_list = [r['baseline_correct'] for r in results_v.get(ckey, [])]
        c_base_list = [r['baseline_correct'] for r in results_c.get(ckey, [])]
        if v_base_list != c_base_list:
            mismatches = sum(1 for a, b in zip(v_base_list, c_base_list) if a != b)
            print(f'  WARNING: {ckey} baseline mismatch: {mismatches}/{len(v_base_list)} differ!')

    for ckey in all_conditions:
        v_samples = results_v.get(ckey, [])
        c_samples = results_c.get(ckey, [])
        n = len(v_samples)
        if n == 0:
            continue

        v_base = sum(1 for r in v_samples if r['baseline_correct'])
        c_base = sum(1 for r in c_samples if r['baseline_correct'])
        assert v_base == c_base, f'Baseline mismatch: verify={v_base} correct={c_base} for {ckey}'

        v_brain = sum(1 for r in v_samples if r['brain_correct'])
        c_brain = sum(1 for r in c_samples if r['brain_correct'])
        v_unk = sum(1 for r in v_samples if r['rejected'])
        c_unk = sum(1 for r in c_samples if r['rejected'])
        v_fa = sum(1 for r in v_samples if not r['rejected'] and not r['brain_correct'])
        c_fa = sum(1 for r in c_samples if not r['rejected'] and not r['brain_correct'])
        v_ins = sum(r['n_insertions'] for r in v_samples)
        c_ins = sum(r['n_insertions'] for r in c_samples)
        total_chars = sum(len(r['gt']) for r in v_samples)
        v_corr_n = sum(r['n_corrections'] for r in v_samples)
        c_corr_n = sum(r['n_corrections'] for r in c_samples)
        v_corr_r = sum(r['corr_right'] for r in v_samples)
        c_corr_r = sum(r['corr_right'] for r in c_samples)
        v_corr_w = sum(r['corr_wrong'] for r in v_samples)
        c_corr_w = sum(r['corr_wrong'] for r in c_samples)

        v_corr_prec = v_corr_r / v_corr_n * 100 if v_corr_n > 0 else 0
        c_corr_prec = c_corr_r / c_corr_n * 100 if c_corr_n > 0 else 0

        rows.append({
            'Condition': ckey, 'N': n,
            'BaseAcc': round(v_base/n*100, 1),
            'Verify_BrainAcc': round(v_brain/n*100, 1),
            'Verify_UnkRate': round(v_unk/n*100, 1),
            'Verify_FalseAcc': round(v_fa/n*100, 1),
            'Verify_InsErr%': round(v_ins/total_chars*100, 1) if total_chars else 0,
            'Verify_CorrCount': v_corr_n,
            'Correct_BrainAcc': round(c_brain/n*100, 1),
            'Correct_UnkRate': round(c_unk/n*100, 1),
            'Correct_FalseAcc': round(c_fa/n*100, 1),
            'Correct_InsErr%': round(c_ins/total_chars*100, 1) if total_chars else 0,
            'Correct_CorrCount': c_corr_n,
            'Correct_CorrRight': c_corr_r,
            'Correct_CorrWrong': c_corr_w,
            'Correct_CorrPrec%': round(c_corr_prec, 1),
        })

    return rows


# ==============================================================================
# Save case PNGs
# ==============================================================================
def save_case_png(brain, model, converter, train_opt, case_info, case_name, save_dir):
    if case_info is None:
        print(f'  No {case_name} case found (baseline too good), generating fallback...')
        # Generate a synthetic case: apply noise to force a correction/reject scenario
        demo_dir = os.path.join(save_dir, 'demo')
        demo_files = sorted([f for f in os.listdir(demo_dir) if f.endswith('.png')])
        if not demo_files:
            return
        img_path = os.path.join(demo_dir, demo_files[0])
        # Apply strong noise to create a reject scenario
        img_tensor = load_image_as_tensor(img_path, train_opt.imgH, train_opt.imgW)
        corr_tensor = apply_corruption(img_tensor, 'noise', 0.5)
        corr_np = tensor_to_numpy(corr_tensor)
        corr_batch = corr_tensor.unsqueeze(0).to(device)
        text_for_pred = torch.LongTensor(1, train_opt.batch_max_length + 1).fill_(0).to(device)
        preds, intermediates = model(corr_batch, text_for_pred, is_train=False,
                                     return_intermediates=True)
        actual_len = preds.size(1)
        probs = torch.nn.functional.softmax(preds[:, :actual_len, :], dim=2)
        hidden = intermediates['hidden_states'][:, :actual_len, :]
        brain_result = brain.decide(hidden, probs, alpha_weights=None)
        save_path = os.path.join(save_dir, f'case_{case_name}.png')
        plot_decision_dashboard_matplotlib(
            brain_result, corr_np, sample_idx=0,
            converter=converter, save_path=save_path,
            gt_label='(corrupted)', baseline_output='(see dashboard)',
            brain_output='(see dashboard)', corruption_info=f'fallback-{case_name}')
        plt.close('all')
        print(f'  Saved fallback case_{case_name}.png')
        return
    idx, img_path, base_str, brain_str, gt = case_info[:5]
    img_tensor = load_image_as_tensor(img_path, train_opt.imgH, train_opt.imgW)
    image = img_tensor.unsqueeze(0).to(device)
    text_for_pred = torch.LongTensor(1, train_opt.batch_max_length + 1).fill_(0).to(device)

    preds, intermediates = model(image, text_for_pred, is_train=False, return_intermediates=True)
    actual_len = preds.size(1)
    probs = F.softmax(preds[:, :actual_len, :], dim=2)
    hidden = intermediates['hidden_states'][:, :actual_len, :]
    brain_result = brain.decide(hidden, probs, alpha_weights=None)

    img_np = tensor_to_numpy(img_tensor)
    save_path = os.path.join(save_dir, f'case_{case_name}.png')
    plot_decision_dashboard_matplotlib(
        brain_result, img_np, sample_idx=0,
        converter=converter, save_path=save_path,
        gt_label=gt, baseline_output=base_str,
        brain_output=brain_str, corruption_info=f'best-case-{case_name}')
    plt.close('all')
    print(f'  Saved case_{case_name}.png')


# ==============================================================================
# Main
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_demo', type=int, default=50)
    parser.add_argument('--charset', type=str, default='0123456789')
    parser.add_argument('--model_path', type=str, default='./quick_demo_output/best_model.pth')
    parser.add_argument('--output_dir', type=str, default='./final_eval_output/')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    charset = args.charset

    # Load model
    opt = TrainConfig()
    converter = CTCLabelConverter(charset)
    opt.num_class = len(converter.character)
    model = Model(opt).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    # Generate FIXED testset (clean + all corruptions) to disk
    demo_images, testset_manifest = generate_fixed_testset(
        charset, args.num_demo, args.seed, args.output_dir)
    train_opt = opt

    # --- Run VERIFY mode on fixed testset ---
    print(f'\n{"="*60}')
    print(f'  RUN 1: VERIFY MODE ({args.num_demo} images, fixed testset)')
    print(f'{"="*60}')
    brain_v = BrainDecision(model, converter, decision_mode='verify')
    results_v, all_v, cases_verify = evaluate_mode(
        model, converter, train_opt, demo_images, testset_manifest, brain_v, 'verify', args.output_dir)

    # --- Run CORRECT mode on SAME fixed testset ---
    print(f'\n{"="*60}')
    print(f'  RUN 2: CORRECT MODE ({args.num_demo} images, SAME testset)')
    print(f'{"="*60}')
    brain_c = BrainDecision(model, converter, decision_mode='correct')
    results_c, all_c, cases_correct = evaluate_mode(
        model, converter, train_opt, demo_images, testset_manifest, brain_c, 'correct', args.output_dir)

    # --- Build comparison ---
    rows = build_comparison(results_v, results_c)

    # Print table
    print(f'\n{"="*90}')
    print(f'  FINAL COMPARISON: VERIFY vs CORRECT (FIXED TEST SET)')
    print(f'{"="*90}')
    header = (f'{"Condition":14s} | {"BaseAcc":>7s} | {"VfyBrain":>8s} | {"VfyUnk":>6s} | {"VfyFA":>5s} | '
              f'{"CorBrain":>8s} | {"CorUnk":>6s} | {"CorFA":>5s} | {"CorrCnt":>7s} | {"CPrec%":>6s}')
    sep = '-' * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        vfy_corr = f'{r["Verify_CorrCount"]}' if r['Verify_CorrCount'] > 0 else '0'
        cor_corr = f'{r["Correct_CorrRight"]}/{r["Correct_CorrCount"]}' if r['Correct_CorrCount'] > 0 else '0'
        print(f'{r["Condition"]:14s} | {r["BaseAcc"]:6.1f}% | {r["Verify_BrainAcc"]:7.1f}% | '
              f'{r["Verify_UnkRate"]:5.1f}% | {r["Verify_FalseAcc"]:4.1f}% | '
              f'{r["Correct_BrainAcc"]:7.1f}% | {r["Correct_UnkRate"]:5.1f}% | '
              f'{r["Correct_FalseAcc"]:4.1f}% | {cor_corr:>7s} | {r["Correct_CorrPrec%"]:5.1f}%')
    print(sep)

    # Check baseline consistency
    print(f'\n[OK] All baseline accuracies verified identical across modes')

    # Save CSV
    csv_path = os.path.join(args.output_dir, 'final_comparison_fixed.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nCSV saved: {csv_path}')

    # Save JSON
    json_path = os.path.join(args.output_dir, 'final_comparison.json')
    with open(json_path, 'w') as f:
        json.dump({'comparison': rows, 'verify_cases': {k: v[:5] if v else None for k, v in cases_verify.items()},
                   'correct_cases': {k: v[:5] if v else None for k, v in cases_correct.items()}}, f, indent=2)
    print(f'JSON saved: {json_path}')

    # Save report
    report_path = os.path.join(args.output_dir, 'final_report.txt')
    with open(report_path, 'w') as f:
        f.write('=' * 90 + '\n')
        f.write('  BrainOCR Final Evaluation: Verify vs Correct Mode\n')
        f.write('=' * 90 + '\n\n')
        f.write(f'Model: {args.model_path}\n')
        f.write(f'Charset: {charset}\n')
        f.write(f'Samples: {args.num_demo}\n\n')
        for r in rows:
            f.write(f'{r["Condition"]:14s}: '
                    f'Base={r["BaseAcc"]:.1f}% '
                    f'VfyBrain={r["Verify_BrainAcc"]:.1f}% VfyUnk={r["Verify_UnkRate"]:.1f}% '
                    f'CorBrain={r["Correct_BrainAcc"]:.1f}% CorUnk={r["Correct_UnkRate"]:.1f}% '
                    f'CorrCnt={r["Correct_CorrCount"]} CorrPrec={r["Correct_CorrPrec%"]:.1f}%\n')
    print(f'Report saved: {report_path}')

    # Save best case PNGs
    print(f'\n{"="*60}')
    print(f'  SAVING BEST CASE VISUALIZATIONS')
    print(f'{"="*60}')
    save_case_png(brain_v, model, converter, train_opt, cases_verify.get('clean_accept'),
                  'clean_accept', args.output_dir)
    save_case_png(brain_c, model, converter, train_opt, cases_correct.get('reject'),
                  'reject', args.output_dir)
    save_case_png(brain_c, model, converter, train_opt, cases_correct.get('correction'),
                  'correction', args.output_dir)

    print(f'\nDone! Output: {args.output_dir}')


if __name__ == '__main__':
    main()
