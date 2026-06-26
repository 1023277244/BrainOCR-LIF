"""
Brain-Inspired Decision Module for Robust Text Recognition
===========================================================
Implements four brain-inspired mechanisms on top of an existing OCR model:
  1. Prototype Memory  — per-class feature prototypes from classifier weights
  2. Attention Decision — spatial/sequential attention re-weighting
  3. Candidate Competition — Top-k reranking via multi-source score fusion
  4. Reject Mechanism  — output [UNKNOWN] when uncertain

Architecture:
  visual_feature → prototype_similarity ─┐
  attention_alpha → attention_score ──────┤
  model_logits → softmax → topk_probs ────┤
                                          ├→ fused_score → competition → output / [UNKNOWN]
                                          └→ reject checks (conf, margin, proto_sim)

Reference:
  HierCode (2024) — Hierarchical Codebook for Zero-shot Chinese Text Recognition
  Brain-inspired cognitive architecture: State → Memory → Competition → Decision
"""

import torch
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# 1. PROTOTYPE MEMORY
# ==============================================================================

class PrototypeBank:
    """
    Builds a memory bank of class prototypes from the trained classifier weights.
    Each prototype is the "ideal feature vector" for that character class.

    For Attention-based models, prototypes come from generator.weight.
    For CTC-based models, prototypes come from the Linear prediction layer.

    Similarity is measured via cosine similarity.
    """

    def __init__(self, classifier_weight, character_list):
        """
        Args:
            classifier_weight: torch.Tensor of shape [num_classes, hidden_dim]
                               The weight matrix of the final classification layer.
            character_list: list of characters corresponding to each row.
        """
        self.character_list = character_list
        # L2-normalize prototypes for cosine similarity
        self.prototypes = F.normalize(classifier_weight.float(), p=2, dim=1)  # [C, D]
        self.num_classes = self.prototypes.size(0)
        self.hidden_dim = self.prototypes.size(1)

    def similarity(self, hidden_state):
        """
        Compute cosine similarity between hidden states and all prototypes.

        Args:
            hidden_state: torch.Tensor [B, D] or [B, T, D]

        Returns:
            sim: torch.Tensor [B, C] or [B, T, C], cosine similarities in [0, 2]
        """
        if hidden_state.dim() == 2:
            hidden_norm = F.normalize(hidden_state.float(), p=2, dim=1)  # [B, D]
            sim = torch.mm(hidden_norm, self.prototypes.t())  # [B, C]
        elif hidden_state.dim() == 3:
            B, T, D = hidden_state.shape
            hidden_norm = F.normalize(hidden_state.float(), p=2, dim=2)  # [B, T, D]
            sim = torch.bmm(hidden_norm, self.prototypes.t().unsqueeze(0).expand(B, -1, -1))  # [B, T, C]
        return sim

    def get_similarity_for_classes(self, hidden_state, class_indices):
        """
        Get prototype similarity only for specific candidate classes (efficient for Top-k).

        Args:
            hidden_state: [B, D]
            class_indices: [B, K], indices of candidate classes

        Returns:
            sims: [B, K]
        """
        B, K = class_indices.shape
        hidden_norm = F.normalize(hidden_state.float(), p=2, dim=1)  # [B, D]
        # Gather prototypes for these indices
        selected_protos = self.prototypes[class_indices.view(-1)]  # [B*K, D]
        selected_protos = selected_protos.view(B, K, -1)  # [B, K, D]
        sims = torch.bmm(selected_protos, hidden_norm.unsqueeze(-1)).squeeze(-1)  # [B, K]
        return sims


# ==============================================================================
# 2. ATTENTION SCORE EXTRACTION
# ==============================================================================

def compute_attention_score(alpha_weights, pooling='entropy'):
    """
    Derive a decision-quality score from the attention distribution.
    A "sharp" attention (highly focused) → high confidence.
    A "flat" attention (uncertain, spread out) → low confidence.

    Also computes spatial concentration for visualization.

    Args:
        alpha_weights: list of torch.Tensor [B, T_enc] or stacked [B, T_dec, T_enc]
        pooling: 'entropy' | 'max' | 'variance'

    Returns:
        attn_score: float or [B] tensor, the attention quality score (higher = more decisive)
        attn_entropy: [B, T_dec] attention entropy per step
    """
    if isinstance(alpha_weights, list):
        alpha_stack = torch.stack(alpha_weights, dim=1)  # [B, T_dec, T_enc]
    else:
        alpha_stack = alpha_weights

    B, T_dec, T_enc = alpha_stack.shape

    # Per-step attention entropy (lower = sharper, better)
    eps = 1e-8
    entropy = -(alpha_stack * torch.log(alpha_stack + eps)).sum(dim=-1)  # [B, T_dec]
    max_entropy = np.log(T_enc)
    # Normalize: 1 = perfectly sharp, 0 = completely flat
    sharpness = 1.0 - (entropy / max_entropy)  # [B, T_dec]

    # Overall attention score: mean sharpness across decoding steps
    attn_score = sharpness.mean(dim=-1)  # [B]

    return attn_score, entropy, sharpness


# ==============================================================================
# 3. CANDIDATE COMPETITION
# ==============================================================================

def candidate_competition(
    probs,          # [B, T, C] or [B, C]
    prototype_sim,  # [B, C] or [B, T, C]
    attn_score,     # [B] or [B, T]
    top_k=5,
    w_prob=0.5,
    w_proto=0.3,
    w_attn=0.2,
    special_mask=None,  # [C] bool, True = exclude from candidate pool
):
    """
    Multi-source score fusion for Top-k candidate reranking.

    For each sample (and each timestep), the fused score is:
        fused = w_prob * prob_norm + w_proto * proto_norm + w_attn * attn_norm

    Args:
        probs: [B, T, C] probability distributions from softmax
        prototype_sim: [B, T, C] cosine similarity to prototypes
        attn_score: [B, T] attention sharpness per step
        top_k: number of candidates to retain
        w_prob, w_proto, w_attn: fusion weights
        special_mask: [C] bool tensor, True = exclude class (set score to -inf)

    Returns:
        topk_chars: [B, T, K] character indices
        topk_scores: [B, T, K] fused confidence scores
        all_fused_scores: [B, T, C] full fused score matrix
        score_breakdown: dict with individual score components
    """
    B, T, C = probs.shape

    # Normalize each score source to [0, 1] range
    prob_norm = probs  # [B, T, C]

    # Prototype similarity: shift from [-1, 1] to [0, 1]
    proto_norm = (prototype_sim + 1.0) / 2.0  # [B, T, C]

    # Attention score: expand to [B, T, 1] for broadcasting
    attn_norm = attn_score.unsqueeze(-1).expand(-1, -1, C)  # [B, T, C]

    # Fused score
    fused = w_prob * prob_norm + w_proto * proto_norm + w_attn * attn_norm  # [B, T, C]

    # Mask special tokens (e.g., [CTCblank], [GO], [s])
    if special_mask is not None:
        mask = special_mask.unsqueeze(0).unsqueeze(0).expand(B, T, -1)  # [B, T, C]
        fused = fused.masked_fill(mask, float('-inf'))
        # Also renormalize probabilities after excluding special tokens
        prob_norm = prob_norm.masked_fill(mask, 0.0)
        prob_sum = prob_norm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        prob_norm = prob_norm / prob_sum
        proto_norm = proto_norm.masked_fill(mask, 0.0)
        proto_sum = proto_norm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        proto_norm = proto_norm / proto_sum
        # Recompute fused after renormalization
        fused = w_prob * prob_norm + w_proto * proto_norm + w_attn * attn_norm  # [B, T, C]
        fused = fused.masked_fill(mask, float('-inf'))

    # Get Top-k
    topk_scores, topk_indices = fused.topk(k=min(top_k, C), dim=-1)  # [B, T, K] each

    score_breakdown = {
        'prob_score': prob_norm,
        'proto_score': proto_norm,
        'attn_score_broadcast': attn_norm,
        'fused_score': fused,
    }

    return topk_indices, topk_scores, fused, score_breakdown


# ==============================================================================
# 4. REJECT MECHANISM
# ==============================================================================

def reject_or_output(
    topk_scores,       # [B, T, K]
    topk_indices,      # [B, T, K]
    character_list,    # list of characters
    threshold_conf=0.55,
    threshold_margin=0.08,
    threshold_proto=0.3,
    prototype_sim_for_top1=None,  # [B, T] optional per-step proto similarity
):
    """
    Decide whether to output the winning character or [UNKNOWN].

    Three rejection conditions (any one triggers rejection):
        1. Confidence too low:      winner_score < threshold_conf
        2. Competition too close:   winner_score - runner_up < threshold_margin
        3. Prototype match too weak: proto_sim < threshold_proto

    Args:
        topk_scores: [B, T, K] fused scores for top-k candidates
        topk_indices: [B, T, K] class indices
        character_list: character vocabulary
        threshold_conf: minimum winner score to accept
        threshold_margin: minimum gap between winner and second
        threshold_proto: minimum prototype similarity to accept
        prototype_sim_for_top1: [B, T] prototype similarity for the winner (optional)

    Returns:
        outputs: list of strings (char or '[UNKNOWN]')
        reject_flags: [B, T] boolean tensor (True = rejected)
        reject_reasons: list of dicts explaining why each position was rejected
    """
    B, T, K = topk_scores.shape

    winner_scores = topk_scores[:, :, 0]       # [B, T]
    runner_scores = topk_scores[:, :, 1] if K > 1 else torch.zeros_like(winner_scores)
    winner_indices = topk_indices[:, :, 0]      # [B, T]

    # Condition 1: Low confidence
    cond_low_conf = winner_scores < threshold_conf

    # Condition 2: Close competition (small margin)
    margin = winner_scores - runner_scores
    cond_close_margin = margin < threshold_margin

    # Condition 3: Low prototype similarity
    if prototype_sim_for_top1 is not None:
        cond_low_proto = prototype_sim_for_top1 < threshold_proto
    else:
        cond_low_proto = torch.zeros(B, T, dtype=torch.bool, device=topk_scores.device)

    # Combine: rejected if ANY condition is true
    reject_flags = cond_low_conf | cond_close_margin | cond_low_proto  # [B, T]

    # Build outputs
    outputs = []
    reject_reasons = []

    for b in range(B):
        seq_output = []
        seq_reasons = []
        for t in range(T):
            if reject_flags[b, t]:
                seq_output.append('[UNKNOWN]')
                reasons = []
                if cond_low_conf[b, t]:
                    reasons.append(f'low_conf({winner_scores[b,t]:.3f})')
                if cond_close_margin[b, t]:
                    reasons.append(f'close_margin({margin[b,t]:.3f})')
                if cond_low_proto[b, t]:
                    reasons.append(f'low_proto({prototype_sim_for_top1[b,t]:.3f})')
                seq_reasons.append('|'.join(reasons))
            else:
                char_idx = winner_indices[b, t].item()
                seq_output.append(character_list[char_idx])
                seq_reasons.append('accepted')
        outputs.append(''.join(seq_output))
        reject_reasons.append(seq_reasons)

    return outputs, reject_flags, reject_reasons


# ==============================================================================
# 4b. LEAKY EVIDENCE ACCUMULATOR (LIF neuron model)
# ==============================================================================

class LeakyEvidenceAccumulator:
    """
    Leaky Integrate-and-Fire (LIF) evidence accumulation for CTC sequences.
    Mimics how biological neurons accumulate evidence over time before firing.

    For each CTC timestep t:
        evidence_t = w_score * winner_score + w_proto * proto_sim + w_margin * margin
        V_t = leak * V_{t-1} + evidence_t          (membrane potential)
        if V_t > fire_threshold: output ACCEPT (fire & reset)
        if V_t stays low for too long: output REJECT

    This naturally filters short-duration background noise that produces
    transient high-confidence spikes but cannot sustain evidence over time
    (e.g., prefix insertion "27776993" where "2777" is noise).

    Reference: Gerstner et al., "Neuronal Dynamics" (Cambridge, 2014), Ch.1
    """

    def __init__(self, leak=0.7, fire_threshold=0.55, rest_potential=0.0,
                 w_score=0.5, w_proto=0.3, w_margin=0.2,
                 min_sustain_steps=2):
        """
        Args:
            leak: leak factor [0,1]. Lower = faster decay, better noise suppression.
            fire_threshold: membrane potential threshold for accepting a character.
            rest_potential: baseline potential (default 0).
            w_score, w_proto, w_margin: evidence fusion weights.
            min_sustain_steps: minimum timesteps evidence must stay above threshold
                              to fire (prevents single-frame noise spikes).
        """
        self.leak = leak
        self.fire_threshold = fire_threshold
        self.rest = rest_potential
        self.w_score = w_score
        self.w_proto = w_proto
        self.w_margin = w_margin
        self.min_sustain_steps = min_sustain_steps

    def accumulate(self, winner_scores, margins, proto_sim_for_winner=None):
        """
        Run leaky evidence accumulation across CTC timesteps.

        Args:
            winner_scores: [B, T] fused scores for the winner at each position
            margins: [B, T] winner-runner margin at each position
            proto_sim_for_winner: [B, T] prototype similarity for winner (optional)

        Returns:
            potentials: [B, T] membrane potential at each timestep
            fire_decisions: [B, T] boolean, True = character accepted (fired)
            avg_evidence: [B] average evidence potential across all timesteps
            firing_rate: [B] fraction of timesteps that fired
        """
        B, T = winner_scores.shape

        # Compute per-timestep evidence
        evidence = self.w_score * winner_scores.clone()
        evidence += self.w_margin * margins.clone()
        if proto_sim_for_winner is not None:
            # Normalize proto similarity from [-1,1] to [0,1]
            proto_norm = (proto_sim_for_winner + 1.0) / 2.0
            evidence += self.w_proto * proto_norm
        else:
            evidence += self.w_proto * 0.5  # neutral default

        # Leaky integration along temporal axis
        potentials = torch.zeros(B, T, device=winner_scores.device)
        fire_decisions = torch.zeros(B, T, dtype=torch.bool, device=winner_scores.device)
        sustain_counter = torch.zeros(B, device=winner_scores.device)

        V = torch.full((B,), self.rest, device=winner_scores.device)

        for t in range(T):
            # Leak
            V = self.leak * V
            # Integrate
            V = V + evidence[:, t]
            # Clip to reasonable range
            V = torch.clamp(V, 0.0, 2.0)
            potentials[:, t] = V

            # Fire decision: potential above threshold AND sustained
            above_thresh = (V > self.fire_threshold)
            # Count consecutive above-threshold steps
            sustain_counter = torch.where(above_thresh, sustain_counter + 1,
                                          torch.zeros_like(sustain_counter))
            # Fire when sustained long enough
            fire_now = above_thresh & (sustain_counter >= self.min_sustain_steps)

            fire_decisions[:, t] = fire_now
            # Reset after firing (refractory-like)
            V = torch.where(fire_now, self.rest, V)

        avg_evidence = potentials.mean(dim=1)   # [B]
        firing_rate = fire_decisions.float().mean(dim=1)  # [B]

        return potentials, fire_decisions, avg_evidence, firing_rate


# ==============================================================================
# 5. MAIN BRAIN DECISION CLASS (orchestrator)
# ==============================================================================

class BrainDecision:
    """
    Orchestrator that wraps all four brain-inspired mechanisms.

    Usage:
        brain = BrainDecision(model, converter)
        result = brain.decide(hidden_states, probs, alpha_weights)
        # result contains final output, topk candidates, scores, visualizations
    """

    def __init__(self, model, converter, opt=None, decision_mode='verify'):
        self.converter = converter
        self.character = converter.character
        self.opt = opt
        self.decision_mode = decision_mode  # 'verify' | 'correct'

        # Extract prototypes from prediction head
        if hasattr(model, 'module'):
            pred_module = model.module.Prediction
        else:
            pred_module = model.Prediction

        if hasattr(pred_module, 'generator'):
            # Attention model
            classifier_weight = pred_module.generator.weight.data.clone()
        else:
            # CTC model
            classifier_weight = pred_module.weight.data.clone()

        # Adjust character list to match classifier dimensions
        # The converter.character includes special tokens like [GO], [s], [CTCblank]
        num_special = classifier_weight.size(0) - (len(self.character) - len(
            [t for t in self.character if t in ['[GO]', '[s]', '[CTCblank]']]))
        # simpler: use the character list as-is, matching by index
        if classifier_weight.size(0) == len(self.character):
            char_list = self.character
        else:
            # Fallback: create indexed character list
            char_list = [f'cls_{i}' for i in range(classifier_weight.size(0))]
            # Map known characters
            for i, c in enumerate(self.character):
                if i < len(char_list):
                    char_list[i] = c

        self.prototype_bank = PrototypeBank(classifier_weight, char_list)

        # Build mask to exclude special tokens from candidate pool
        # [CTCblank], [GO], [s] are not valid output characters
        special_tokens = ['[CTCblank]', '[GO]', '[s]']
        self.special_mask = torch.zeros(len(self.character), dtype=torch.bool, device=device)
        for i, ch in enumerate(self.character):
            if ch in special_tokens:
                self.special_mask[i] = True

        # Auto-detect CTC mode and set appropriate defaults
        self.is_ctc = ('[CTCblank]' in self.character)

        # Default thresholds and fusion weights
        # CTC: lower thresholds + reweighted fusion (no alpha channel)
        if self.is_ctc:
            self.threshold_conf = 0.15
            self.threshold_margin = 0.03
            self.threshold_proto = -0.5  # cosine sim can be negative
            self.w_prob = 0.6   # rely more on probability (renormalized)
            self.w_proto = 0.3
            self.w_attn = 0.1   # less attention weight (no alpha in CTC)
        else:
            self.threshold_conf = 0.55
            self.threshold_margin = 0.08
            self.threshold_proto = 0.3
            self.w_prob = 0.5
            self.w_proto = 0.3
            self.w_attn = 0.2

        self.top_k = 5

        # Leaky evidence accumulator (LIF neuron) for noise suppression
        self.lif = LeakyEvidenceAccumulator(
            leak=0.7, fire_threshold=0.40, min_sustain_steps=1,
            w_score=0.5, w_proto=0.3, w_margin=0.2)

    def decide(self, hidden_states, probs, alpha_weights=None):
        """
        Main decision pipeline.

        Args:
            hidden_states: [B, T, D] — hidden states before the final linear projection
            probs: [B, T, C] — softmax probabilities from the model
            alpha_weights: list of [B, T_enc] or [B, T, T_enc] — attention weights

        Returns:
            result: dict with keys:
                - 'output_text': list of str, final output sequences (with [UNKNOWN])
                - 'topk_chars': [B, T, K] class indices
                - 'topk_fused_scores': [B, T, K] fused scores
                - 'reject_flags': [B, T] boolean
                - 'reject_reasons': list of list of str
                - 'proto_sim': [B, T, C] prototype similarity matrix
                - 'attn_score': [B] attention sharpness
                - 'attn_entropy': [B, T_dec] attention entropy
                - 'fused_scores': [B, T, C] full fused score matrix
                - 'winner_scores': [B, T] winner confidence
                - 'margin': [B, T] gap between winner and runner-up
        """
        B, T, C = probs.shape

        # --- 1. Prototype similarity ---
        proto_sim = self.prototype_bank.similarity(hidden_states)  # [B, T, C]

        # --- 2. Attention score ---
        if alpha_weights is not None:
            attn_score, attn_entropy, attn_sharpness = compute_attention_score(alpha_weights)
            # Expand to per-timestep: [B] -> [B, T]
            attn_per_step = attn_score.unsqueeze(-1).expand(-1, T)
        else:
            attn_score = torch.ones(B, device=probs.device)
            attn_entropy = torch.zeros(B, 1, device=probs.device)
            attn_sharpness = torch.ones(B, 1, device=probs.device)
            attn_per_step = torch.ones(B, T, device=probs.device)

        # --- 3. Candidate competition ---
        topk_indices, topk_fused, fused_all, score_breakdown = candidate_competition(
            probs, proto_sim, attn_per_step,
            top_k=min(self.top_k, C),
            w_prob=self.w_prob,
            w_proto=self.w_proto,
            w_attn=self.w_attn,
            special_mask=self.special_mask if self.special_mask.any() else None,
        )

        # --- 4. Prototype similarity for winners ---
        winner_indices = topk_indices[:, :, 0]  # [B, T]
        B_idx = torch.arange(B, device=probs.device).unsqueeze(-1).expand(-1, T)
        T_idx = torch.arange(T, device=probs.device).unsqueeze(0).expand(B, -1)
        proto_sim_for_top1 = proto_sim[B_idx, T_idx, winner_indices]  # [B, T]

        # --- 4b. Leaky evidence accumulation (LIF neuron) ---
        winner_scores = topk_fused[:, :, 0]                            # [B, T]
        margin = winner_scores - (topk_fused[:, :, 1] if topk_fused.size(-1) > 1
                                   else torch.zeros_like(winner_scores))
        potentials, fire_decisions, avg_evidence, firing_rate = self.lif.accumulate(
            winner_scores, margin, proto_sim_for_top1)

        # --- 5. Reject decision ---
        output_texts, reject_flags, reject_reasons = reject_or_output(
            topk_fused, topk_indices, self.character,
            threshold_conf=self.threshold_conf,
            threshold_margin=self.threshold_margin,
            threshold_proto=self.threshold_proto,
            prototype_sim_for_top1=proto_sim_for_top1,
        )
        # Combine: LIF only ADDS rejections (noise suppression), never overrules
        # A position is REJECTED if: static reject, OR (LOW evidence + LIF didn't fire)
        # LIF non-fire alone is NOT enough — avoid false rejections on clean chars
        low_evidence = (winner_scores < 0.30) & (proto_sim_for_top1 < 0.0)
        combined_reject = reject_flags | (low_evidence & ~fire_decisions)

        # Update output texts based on combined rejection
        combined_outputs = []
        combined_reasons = []
        for b in range(B):
            seq = []
            seq_reasons = []
            for t in range(T):
                if combined_reject[b, t]:
                    seq.append('[UNKNOWN]')
                    reasons = []
                    if reject_flags[b, t]:
                        reasons.append(reject_reasons[b][t])
                    if not fire_decisions[b, t]:
                        reasons.append(f'lif_no_fire(V={potentials[b,t]:.2f})')
                    seq_reasons.append('|'.join(reasons))
                else:
                    idx = winner_indices[b, t].item()
                    seq.append(self.character[idx] if idx < len(self.character) else '?')
                    seq_reasons.append('fired')
            combined_outputs.append(''.join(seq))
            combined_reasons.append(seq_reasons)

        # --- 6. Assemble result ---
        # Clean up output texts
        clean_outputs = []
        for text in combined_outputs:
            text = text.replace('[GO]', '').replace('[s]', '').replace('[CTCblank]', '')
            clean_outputs.append(text)

        result = {
            'output_text': clean_outputs,
            'raw_output': combined_outputs,
            'topk_indices': topk_indices,        # [B, T, K]
            'topk_fused_scores': topk_fused,      # [B, T, K]
            'reject_flags': combined_reject,        # [B, T] — combined static+LIF
            'reject_flags_static': reject_flags,   # [B, T] — original static reject
            'reject_reasons': combined_reasons,
            'proto_sim': proto_sim,                # [B, T, C]
            'attn_score': attn_score,              # [B]
            'attn_entropy': attn_entropy,          # [B, T_dec]
            'attn_sharpness': attn_sharpness,      # [B, T_dec]
            'fused_scores': fused_all,             # [B, T, C]
            'winner_scores': winner_scores,         # [B, T]
            'margin': margin,                       # [B, T]
            'score_breakdown': score_breakdown,
            # LIF (leaky evidence accumulator)
            'membrane_potential': potentials,       # [B, T]
            'fire_decisions': fire_decisions,       # [B, T]
            'avg_evidence': avg_evidence,           # [B]
            'firing_rate': firing_rate,             # [B]
        }

        return result

    def set_thresholds(self, conf=None, margin=None, proto=None):
        """Update rejection thresholds."""
        if conf is not None:
            self.threshold_conf = conf
        if margin is not None:
            self.threshold_margin = margin
        if proto is not None:
            self.threshold_proto = proto

    def set_fusion_weights(self, w_prob=None, w_proto=None, w_attn=None):
        """Update score fusion weights."""
        if w_prob is not None:
            self.w_prob = w_prob
        if w_proto is not None:
            self.w_proto = w_proto
        if w_attn is not None:
            self.w_attn = w_attn

    def selective_correct(self, result, baseline_indices, baseline_positions):
        """
        Selective correction: replace baseline characters with BrainOCR top-1
        when evidence strongly supports an alternative candidate.

        Strict conditions (ALL must be met):
          1. Brain Top1 != baseline character
          2. Brain Top1 fused score > 0.45 (correction_threshold)
          3. Brain Top1 > baseline score by at least 0.10 (min_delta)
          4. margin > 0.08
          5. LIF membrane potential > fire_threshold
          6. Prototype similarity > -0.15

        Args:
            result: brain decision result dict
            baseline_indices: list of (char_idx, timestep) per decoded position
            baseline_positions: list of CTC timesteps

        Returns:
            corrected_output: corrected string (with ? for rejected)
            corrections: list of (pos, from_char, to_char, reason) or None
        """
        if self.decision_mode != 'correct':
            return None, []

        topk_indices = result['topk_indices'][0]        # [T, K]
        topk_fused = result['topk_fused_scores'][0]      # [T, K]
        reject_flags = result['reject_flags'][0]          # [T]
        pot = result.get('membrane_potential',
                         torch.zeros_like(reject_flags))[0]  # [T]
        fire_dec = result.get('fire_decisions',
                              torch.zeros_like(reject_flags))[0]  # [T]
        proto_sim = result['proto_sim'][0]                # [T, C]
        margins = result['margin'][0]                     # [T]

        # Correction parameters
        corr_thresh = 0.45
        min_delta = 0.10
        min_margin = 0.08
        fire_th = self.lif.fire_threshold
        min_proto = -0.15

        output_chars = []
        corrections = []
        n_corrected_right = 0
        n_corrected_wrong = 0

        for i, (char, t_pos) in enumerate(baseline_indices):
            if reject_flags[t_pos]:
                output_chars.append('?')
                continue

            base_char = char
            base_score = topk_fused[t_pos, 0].item()  # top-1 at this position
            brain_top1_idx = topk_indices[t_pos, 0].item()
            brain_top1_score = topk_fused[t_pos, 0].item()

            # Check if correction is warranted
            brain_top1_char = (self.character[brain_top1_idx]
                               if brain_top1_idx < len(self.character) else '?')

            # Get baseline character's fused score
            baseline_idx = None
            for cidx, ch in enumerate(self.character):
                if ch == base_char:
                    baseline_idx = cidx
                    break

            if baseline_idx is not None:
                # Find baseline char's score in the fused score matrix
                baseline_fused = result['fused_scores'][0, t_pos, baseline_idx].item()
            else:
                baseline_fused = 0

            # Decision: correct or keep?
            should_correct = (
                brain_top1_char != base_char
                and brain_top1_score > corr_thresh
                and (brain_top1_score - baseline_fused) > min_delta
                and margins[t_pos] > min_margin
                and pot[t_pos] > fire_th
                and proto_sim[t_pos, brain_top1_idx] > min_proto
                and brain_top1_char not in ('[CTCblank]', '[GO]', '[s]')
            )

            if should_correct:
                output_chars.append(brain_top1_char)
                reason = (f'Top1={brain_top1_char}({brain_top1_score:.2f}) '
                          f'> {base_char}({baseline_fused:.2f}), '
                          f'V={pot[t_pos]:.2f}>{fire_th}')
                corrections.append((i, base_char, brain_top1_char, reason))
            else:
                output_chars.append(base_char)

        # Track correction stats (need GT to determine right/wrong — filled later)
        corrected_output = ''.join(output_chars)
        return corrected_output, corrections


# ==============================================================================
# 6. METRICS COMPUTATION
# ==============================================================================

def compute_metrics(ground_truths, predictions, reject_flags, topk_indices,
                    gt_indices, character_list):
    """
    Compute evaluation metrics for brain-inspired OCR.

    Args:
        ground_truths: list of ground truth strings
        predictions: list of predicted strings (may contain '[UNKNOWN]')
        reject_flags: [B, T] boolean reject flags
        topk_indices: [B, T, K] Top-k class indices
        gt_indices: [B, T] ground truth class indices
        character_list: character vocabulary

    Returns:
        metrics: dict of computed metrics
    """
    total = len(ground_truths)
    total_chars = reject_flags.numel()

    correct = 0
    correct_clean = 0
    num_rejected = 0
    num_false_accept = 0  # accepted but wrong
    topk_recovered = 0

    for i, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        gt_clean = gt.replace('[GO]', '').replace('[s]', '').replace('[CTCblank]', '')
        pred_clean = pred.replace('[GO]', '').replace('[s]', '').replace('[CTCblank]', '').replace('[UNKNOWN]', '')

        if pred_clean == gt_clean:
            correct += 1

        if '[UNKNOWN]' in pred:
            num_rejected += 1
            # Check if the unknown was justified (gt char not in top-k)
        elif pred_clean != gt_clean:
            num_false_accept += 1

    # Per-character metrics
    char_rejected = reject_flags.sum().item()
    char_total = total_chars
    char_correct = 0
    char_false_accept = 0  # not rejected, but wrong
    char_topk_hit = 0

    for b in range(reject_flags.size(0)):
        for t in range(reject_flags.size(1)):
            if t < len(gt_indices[b]):
                gt_idx = gt_indices[b, t].item() if hasattr(gt_indices[b, t], 'item') else gt_indices[b][t]
                if not reject_flags[b, t]:
                    pred_idx = topk_indices[b, t, 0].item()
                    if pred_idx == gt_idx:
                        char_correct += 1
                    else:
                        char_false_accept += 1
                # Check if ground truth is in top-k
                topk_list = topk_indices[b, t].tolist()
                if gt_idx in topk_list:
                    char_topk_hit += 1

    accuracy = correct / total * 100 if total > 0 else 0
    unknown_rate = num_rejected / total * 100 if total > 0 else 0
    false_accept_rate = char_false_accept / char_total * 100 if char_total > 0 else 0
    topk_recovery = char_topk_hit / char_total * 100 if char_total > 0 else 0

    metrics = {
        'Accuracy (%)': round(accuracy, 2),
        'Unknown Rate (%)': round(unknown_rate, 2),
        'False Accept Rate (%)': round(false_accept_rate, 2),
        'Top-k Recovery Rate (%)': round(topk_recovery, 2),
        'Total Samples': total,
        'Total Correct': correct,
        'Total Rejected': num_rejected,
        'Char-level False Accepts': char_false_accept,
        'Char-level Top-k Hits': char_topk_hit,
        'Total Characters': char_total,
    }

    return metrics


# ==============================================================================
# 7. VISUALIZATION HELPERS
# ==============================================================================

def format_decision_dashboard(result, sample_idx=0, converter=None):
    """
    Format a text-based "Brain Decision Dashboard" for one sample.

    Returns a printable string showing:
        - Input probabilities (Top-5)
        - Prototype similarity scores
        - Attention sharpness
        - Competition (fused scores bar chart)
        - Final decision with reason
    """
    lines = []
    lines.append("=" * 70)
    lines.append("              🧠 BRAIN DECISION DASHBOARD")
    lines.append("=" * 70)

    # -- Output --
    output_text = result['output_text'][sample_idx]
    lines.append(f"\n  📝 FINAL OUTPUT:  {output_text}")
    lines.append("-" * 70)

    # -- Per timestep breakdown --
    topk_indices = result['topk_indices'][sample_idx]    # [T, K]
    topk_scores = result['topk_fused_scores'][sample_idx] # [T, K]
    proto_sim = result['proto_sim'][sample_idx]           # [T, C]
    reject_flags = result['reject_flags'][sample_idx]     # [T]
    reject_reasons = result['reject_reasons'][sample_idx] # list of str
    attn_sharpness = result.get('attn_sharpness', None)

    T = topk_indices.size(0)
    # Only show first few timesteps if too many
    display_T = min(T, 10)

    for t in range(display_T):
        is_rejected = reject_flags[t].item()
        status = "❌ REJECTED" if is_rejected else "✅ ACCEPTED"
        reason = reject_reasons[t] if is_rejected else ""

        lines.append(f"\n  ┌─ Position {t} ───────────────── {status}")
        if reason:
            lines.append(f"  │  Reason: {reason}")

        # Top-k candidates
        lines.append(f"  │  Top-{topk_indices.size(-1)} Candidates:")
        for k in range(min(topk_indices.size(-1), 5)):
            idx = topk_indices[t, k].item()
            score = topk_scores[t, k].item()
            bar_len = int(score * 20)
            bar = '█' * bar_len + '░' * (20 - bar_len)
            if converter and idx < len(converter.character):
                char = converter.character[idx]
            else:
                char = f'cls_{idx}'
            marker = ' ← WINNER' if k == 0 and not is_rejected else ''
            lines.append(f"  │    {k+1}. '{char}'  [{bar}] {score:.4f}{marker}")

        # Prototype similarity for winner
        winner_idx = topk_indices[t, 0].item()
        winner_proto = proto_sim[t, winner_idx].item()
        lines.append(f"  │  Prototype sim (winner): {winner_proto:.4f}")

        # Attention info
        if attn_sharpness is not None and t < attn_sharpness.size(1):
            sharp = attn_sharpness[sample_idx, t].item()
            lines.append(f"  │  Attention sharpness:   {sharp:.4f}")

        lines.append(f"  └{'─' * 50}")

    lines.append("\n" + "=" * 70)
    lines.append("  Decision: " + output_text)
    lines.append("=" * 70)

    return '\n'.join(lines)


def plot_decision_dashboard_matplotlib(result, image_numpy, sample_idx=0,
                                        converter=None, save_path=None,
                                        gt_label='', baseline_output='',
                                        brain_output='', corruption_info=''):
    """
    Publication-quality Brain Decision Dashboard.

    Layout (2 rows x 3 cols):
      Row 1:
        [0] Input image + info overlay (GT, Baseline, BrainOCR, Corruption, Status)
        [1] Decision Summary panel (confidence, prototype similarity, margin, verdict)
        [2] Top-5 Candidate Scores (horizontal bar chart, percentages)
      Row 2:
        [0] Prototype Similarity (Top-8)
        [1] Per-position Competition (winner score + margin, color-coded accept/reject)
        [2] Reject Analysis (text summary of what was rejected and why)

    Args:
        result: brain decision result dict
        image_numpy: [H, W, 3] uint8 numpy image
        sample_idx: which sample
        converter: label converter
        save_path: output path
        gt_label: ground truth string
        baseline_output: baseline model output string
        brain_output: brain-enhanced output string (with ? for rejected)
        corruption_info: e.g. 'clean' or 'blur_0.5'
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import matplotlib.patches as mpatches

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 9,
        'axes.titlesize': 11,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
    })

    # --- Compute summary stats ---
    reject_flags = result['reject_flags'][sample_idx]          # [T]
    winner_scores = result['winner_scores'][sample_idx]        # [T]
    margins = result['margin'][sample_idx]                     # [T]
    topk_indices = result['topk_indices'][sample_idx]          # [T, K]
    topk_fused = result['topk_fused_scores'][sample_idx]       # [T, K]
    proto_sim = result['proto_sim'][sample_idx]                # [T, C]
    reject_reasons = result.get('reject_reasons', None)

    n_total = reject_flags.numel()
    n_rejected = reject_flags.sum().item()
    avg_conf = winner_scores.mean().item()

    # Determine overall status
    if n_rejected == 0:
        verdict = 'ACCEPT'
        verdict_color = '#27ae60'
    elif n_rejected == n_total:
        verdict = 'REJECT'
        verdict_color = '#e74c3c'
    else:
        verdict = 'PARTIAL REJECT'
        verdict_color = '#f39c12'

    # --- Find best non-blank position (for Top-k display) ---
    t_show = 0
    for t in range(min(topk_indices.size(0), 26)):
        if topk_fused[t, 0].item() > 0.01:
            t_show = t
            break

    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                  height_ratios=[1, 1.1])

    # ===================================================================
    # [0,0] INPUT IMAGE with Info Overlay
    # ===================================================================
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(image_numpy, cmap='gray' if image_numpy.shape[-1] != 3 else None)
    ax_img.set_title('Input Image', fontweight='bold', fontsize=12)
    ax_img.axis('off')

    # Overlay text lines on the image subplot (below the image, using figure coords)
    info_text = f"GT: {gt_label}\nBaseline: {baseline_output}\nBrainOCR: {brain_output}"
    if corruption_info:
        info_text += f"\nCorruption: {corruption_info}"
    ax_img.text(0.5, -0.25, info_text, transform=ax_img.transAxes,
                fontsize=9, fontfamily='monospace', verticalalignment='top',
                horizontalalignment='center',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#f8f9fa',
                          edgecolor='#dee2e6', alpha=0.9))

    # ===================================================================
    # [0,1] DECISION SUMMARY PANEL
    # ===================================================================
    ax_summary = fig.add_subplot(gs[0, 1])
    ax_summary.axis('off')

    # Compute metrics
    conf_val = avg_conf
    proto_winner = proto_sim[t_show, topk_indices[t_show, 0].item()].item() if topk_indices.size(-1) > 0 else 0
    margin_mean = margins.mean().item() if margins.numel() > 0 else 0

    # Color blocks for metrics
    def color_for(val, low=0.3, mid=0.6):
        if val < low: return '#e74c3c'
        elif val < mid: return '#f39c12'
        else: return '#27ae60'

    y = 0.93
    ax_summary.text(0.05, y, 'DECISION SUMMARY', transform=ax_summary.transAxes,
                    fontsize=13, fontweight='bold', color='#2c3e50')
    y -= 0.10

    # Status badge
    ax_summary.text(0.05, y, f'Status:', transform=ax_summary.transAxes,
                    fontsize=11, fontweight='bold')
    ax_summary.text(0.40, y, f'{verdict}', transform=ax_summary.transAxes,
                    fontsize=13, fontweight='bold', color=verdict_color,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=verdict_color,
                              edgecolor='none', alpha=0.15))
    y -= 0.11

    # Metrics with color-coded bars
    metrics = [
        ('Confidence', conf_val, 0.15, 0.60),
        ('Proto Sim', proto_winner, -0.5, 0.80),
        ('Margin', margin_mean, 0.03, 0.20),
    ]
    for label, val, low_th, high_th in metrics:
        ax_summary.text(0.05, y, f'{label}:', transform=ax_summary.transAxes,
                        fontsize=10, fontweight='bold')
        # Mini bar
        bar_val = max(0, min(1, (val - low_th) / (high_th - low_th + 1e-8)))
        bar_color = '#27ae60' if bar_val > 0.6 else '#f39c12' if bar_val > 0.3 else '#e74c3c'
        bar_bg = ax_summary.inset_axes([0.35, y - 0.01, 0.40, 0.03], transform=ax_summary.transAxes)
        bar_bg.barh(0, 1, color='#ecf0f1', height=1)
        bar_bg.barh(0, bar_val, color=bar_color, height=1)
        bar_bg.set_xlim(0, 1)
        bar_bg.axis('off')
        ax_summary.text(0.78, y, f'{val:.3f}', transform=ax_summary.transAxes,
                        fontsize=9, fontfamily='monospace')
        y -= 0.08

    y -= 0.02
    # Reject count
    ax_summary.text(0.05, y, f'Rejected: {n_rejected}/{n_total} chars',
                    transform=ax_summary.transAxes, fontsize=10,
                    color='#e74c3c' if n_rejected > 0 else '#27ae60')
    y -= 0.07

    # Show per-char reject reasons if any
    if n_rejected > 0 and reject_reasons is not None:
        reasons_text = reject_reasons[sample_idx]
        for i, reason in enumerate(reasons_text[:8]):
            if reason != 'accepted':
                ax_summary.text(0.08, y, f'pos {i}: {reason}',
                                transform=ax_summary.transAxes,
                                fontsize=7, color='#e74c3c', fontfamily='monospace')
                y -= 0.05

    # ===================================================================
    # [0,2] TOP-5 CANDIDATE SCORES (percentage bar chart)
    # ===================================================================
    ax_topk = fig.add_subplot(gs[0, 2])
    chars = []
    scores_pct = []
    for k in range(min(topk_indices.size(-1), 5)):
        idx = topk_indices[t_show, k].item()
        score = topk_fused[t_show, k].item()
        if converter and 0 <= idx < len(converter.character):
            ch = converter.character[idx]
            if ch in ('[CTCblank]', '[GO]', '[s]'):
                continue
            chars.append(ch)
        else:
            chars.append(f'#{idx}')
        scores_pct.append(score * 100)

    # Color: winner green, others blue
    bar_colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(chars))]
    bars = ax_topk.barh(range(len(chars))[::-1], scores_pct[::-1],
                        color=bar_colors[::-1], height=0.55, edgecolor='white')
    ax_topk.set_yticks(range(len(chars))[::-1])
    ax_topk.set_yticklabels(chars[::-1], fontsize=13, fontweight='bold')
    ax_topk.set_xlabel('Fused Score (%)')
    ax_topk.set_title(f'Top-{len(chars)} Candidates (pos {t_show})', fontweight='bold')
    ax_topk.set_xlim(0, max(100, max(scores_pct) * 1.2) if scores_pct else 100)
    for bar, s in zip(bars, scores_pct[::-1]):
        ax_topk.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                     f'{s:.1f}%', va='center', fontsize=10, fontweight='bold')

    # ===================================================================
    # [1,0] PROTOTYPE SIMILARITY (Top-8, real characters only)
    # ===================================================================
    ax_proto = fig.add_subplot(gs[1, 0])
    sim_at_t = proto_sim[t_show]

    # Build mask to exclude special tokens
    special_set = {'[CTCblank]', '[GO]', '[s]'}
    num_classes = len(sim_at_t)
    keep_mask = torch.ones(num_classes, dtype=torch.bool, device=sim_at_t.device)
    if converter:
        for i, ch in enumerate(converter.character):
            if ch in special_set:
                keep_mask[i] = False

    # Filter and take top 8 real characters
    filtered_sim = sim_at_t.clone()
    filtered_sim[~keep_mask] = float('-inf')
    n_real = keep_mask.sum().item()
    topk_n = min(8, n_real)
    top_sim_vals, top_sim_idx = filtered_sim.topk(topk_n)
    top_sim_vals = top_sim_vals.detach().cpu().numpy()
    top_sim_idx = top_sim_idx.detach().cpu().numpy()

    # Find which of these is the winner
    winner_idx = topk_indices[t_show, 0].item()

    proto_chars = []
    for idx in top_sim_idx:
        if converter and 0 <= idx < len(converter.character):
            ch = converter.character[idx]
            proto_chars.append(ch)
        else:
            proto_chars.append(f'#{idx}')

    proto_colors = ['#e74c3c' if idx == winner_idx else '#7f8c8d' for idx in top_sim_idx]
    ax_proto.barh(range(len(proto_chars))[::-1], top_sim_vals[::-1],
                  color=proto_colors[::-1], height=0.55, edgecolor='white')
    ax_proto.set_yticks(range(len(proto_chars))[::-1])
    ax_proto.set_yticklabels(proto_chars[::-1], fontsize=11, fontweight='bold')
    ax_proto.set_xlabel('Cosine Similarity')
    ax_proto.set_title('Prototype Similarity (Top-8)', fontweight='bold')
    ax_proto.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    # Add value labels
    for i, (v, idx) in enumerate(zip(top_sim_vals[::-1], top_sim_idx[::-1])):
        color = '#c0392b' if idx == winner_idx else '#555'
        ax_proto.text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=8, color=color)

    # ===================================================================
    # [1,1] COMPETITION + LIF MEMBRANE POTENTIAL
    # ===================================================================
    ax_comp = fig.add_subplot(gs[1, 1])
    n_pos = min(len(winner_scores), 20)
    x = np.arange(n_pos)
    w_scores = winner_scores[:n_pos].detach().cpu().numpy()
    m_vals = margins[:n_pos].detach().cpu().numpy()
    r_flags = reject_flags[:n_pos].detach().cpu().numpy()

    # Extract LIF data
    if result.get('membrane_potential') is not None:
        mem_pot = result['membrane_potential'][sample_idx, :n_pos].detach().cpu().numpy()
        fire_dec = result.get('fire_decisions',
                              torch.zeros_like(reject_flags))[sample_idx, :n_pos].detach().cpu().numpy()
    else:
        mem_pot = np.zeros(n_pos)
        fire_dec = np.zeros(n_pos, dtype=bool)

    # Bar: winner score (color = combined reject)
    bar_colors_comp = ['#e74c3c' if r else '#2ecc71' for r in r_flags]
    ax_comp.bar(x, w_scores, color=bar_colors_comp, alpha=0.5, edgecolor='white',
                linewidth=0.5, label='Winner Score')

    # Line: LIF membrane potential
    ax_comp.plot(x, mem_pot, 's-', color='#8e44ad', linewidth=2.5, markersize=6,
                 label='Membrane Potential V(t)', zorder=5)
    # Fire threshold
    ax_comp.axhline(y=0.55, color='#8e44ad', linestyle='--', linewidth=1.0,
                    alpha=0.6, label='Fire th (0.55)')

    # Margin
    ax_comp.plot(x, m_vals, 'D-', color='#f39c12', linewidth=1.0, markersize=4,
                 label='Margin', alpha=0.7)

    ax_comp.set_xlabel('CTC Position')
    ax_comp.set_ylabel('Score / Potential')
    ax_comp.set_title('Competition + LIF Membrane Potential', fontweight='bold')
    ax_comp.legend(loc='upper left', fontsize=6, ncol=2)
    ax_comp.set_ylim(0, 1.2)

    # Status labels
    for i, (score, r) in enumerate(zip(w_scores, r_flags)):
        label = 'ACCEPT' if not r else 'REJECT'
        color = '#27ae60' if not r else '#e74c3c'
        ax_comp.text(i, -0.07, label, ha='center', fontsize=6, color=color,
                     fontweight='bold', transform=ax_comp.get_xaxis_transform())

    # ===================================================================
    # [1,2] REJECT ANALYSIS
    # ===================================================================
    ax_rej = fig.add_subplot(gs[1, 2])
    ax_rej.axis('off')

    reject_positions = [i for i, r in enumerate(r_flags) if r]
    accept_positions = [i for i, r in enumerate(r_flags) if not r]

    # Summary text
    ax_rej.text(0.05, 0.95, 'REJECT ANALYSIS', transform=ax_rej.transAxes,
                fontsize=12, fontweight='bold', color='#2c3e50')

    y = 0.82
    ax_rej.text(0.05, y, f'Accepted: {len(accept_positions)}/{n_pos}', transform=ax_rej.transAxes,
                fontsize=10, color='#27ae60', fontweight='bold')
    y -= 0.06
    ax_rej.text(0.05, y, f'Rejected: {len(reject_positions)}/{n_pos}', transform=ax_rej.transAxes,
                fontsize=10, color='#e74c3c', fontweight='bold')
    y -= 0.08

    if reject_positions:
        ax_rej.text(0.05, y, 'Rejected positions:', transform=ax_rej.transAxes,
                    fontsize=9, color='#555')
        y -= 0.05
        for rp in reject_positions[:8]:
            score = w_scores[rp]
            margin = m_vals[rp]
            reason_parts = []
            if score < 0.15:
                reason_parts.append(f'low conf({score:.2f})')
            if margin < 0.03:
                reason_parts.append(f'close margin({margin:.2f})')
            reason_str = ', '.join(reason_parts) if reason_parts else 'unknown'
            ax_rej.text(0.08, y, f'pos {rp}: {reason_str}',
                        transform=ax_rej.transAxes, fontsize=7,
                        color='#e74c3c', fontfamily='monospace')
            y -= 0.05

    # Legend for the whole figure
    legend_elements = [
        mpatches.Patch(facecolor='#2ecc71', alpha=0.75, label='Accepted'),
        mpatches.Patch(facecolor='#e74c3c', alpha=0.75, label='Rejected'),
        mpatches.Patch(facecolor='#f39c12', alpha=0.5, label='Margin line'),
    ]
    ax_rej.legend(handles=legend_elements, loc='lower left', fontsize=7,
                  framealpha=0.8)

    # ===================================================================
    # TITLE with verdict badge
    # ===================================================================
    title = f'Brain Decision Dashboard — {verdict}'
    fig.suptitle(title, fontsize=15, fontweight='bold', color=verdict_color, y=0.99)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white',
                    edgecolor='none')
        print(f'[BrainDecision] Dashboard saved to {save_path}')

    return fig


# ==============================================================================
# 8. IMAGE CORRUPTION UTILITIES (for robust evaluation)
# ==============================================================================

def apply_corruption(image_tensor, corruption_type='occlusion', severity=0.3):
    """
    Apply synthetic corruption to an image tensor for robust evaluation.

    Args:
        image_tensor: torch.Tensor [1, H, W] or [3, H, W], normalized
        corruption_type: 'occlusion' | 'noise' | 'blur' | 'erosion'
        severity: float in [0, 1], strength of corruption

    Returns:
        corrupted: torch.Tensor same shape as input
    """
    import cv2

    # Denormalize: from [-1, 1] to [0, 255]
    img = image_tensor.clone()
    img = (img + 1) / 2 * 255
    img_np = img.squeeze(0).detach().cpu().numpy().astype(np.uint8)  # [H, W]

    if corruption_type == 'occlusion':
        # Add random black/white rectangular occlusions
        h, w = img_np.shape
        num_occlusions = max(1, int(severity * 10))
        for _ in range(num_occlusions):
            oh = np.random.randint(h // 6, h // 3)
            ow = np.random.randint(w // 6, w // 3)
            y = np.random.randint(0, max(1, h - oh))
            x = np.random.randint(0, max(1, w - ow))
            fill_val = np.random.randint(0, 255)
            img_np[y:y+oh, x:x+ow] = fill_val

    elif corruption_type == 'noise':
        # Foreground-aware noise: stronger near text, weaker in blank background
        # This prevents blank areas from looking like "characters with noise"
        h, w = img_np.shape

        # Find foreground: pixels darker than background (text region)
        bg_threshold = np.percentile(img_np, 80)  # top 80% = background
        fg_mask = (img_np < bg_threshold - 10).astype(np.float32)

        # Expand foreground mask to include area around characters
        kernel_size = max(3, int(min(h, w) * 0.04))
        kernel = np.ones((kernel_size, kernel_size), np.float32)
        fg_mask_expanded = cv2.filter2D(fg_mask, -1, kernel)
        fg_mask_expanded = np.clip(fg_mask_expanded, 0, 1)

        # Background mask = inverse
        bg_mask = 1.0 - fg_mask_expanded

        # Strong noise in foreground, weak noise in background
        noise_strong = np.random.randn(*img_np.shape) * severity * 128
        noise_weak = np.random.randn(*img_np.shape) * severity * 40  # ~1/3 strength

        combined_noise = fg_mask_expanded * noise_strong + bg_mask * noise_weak
        img_np = np.clip(img_np.astype(np.float32) + combined_noise, 0, 255).astype(np.uint8)

    elif corruption_type == 'blur':
        # Apply Gaussian blur
        ksize = int(3 + severity * 20)
        if ksize % 2 == 0:
            ksize += 1
        img_np = cv2.GaussianBlur(img_np, (ksize, ksize), 0)

    elif corruption_type == 'erosion':
        # Simulate broken strokes (morphological erosion + dilation)
        kernel_size = int(1 + severity * 5)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        # Randomly erode or dilate
        if np.random.random() > 0.5:
            img_np = cv2.erode(img_np, kernel, iterations=1)
        else:
            img_np = cv2.dilate(img_np, kernel, iterations=1)

    # Re-normalize
    img_t = torch.from_numpy(img_np.astype(np.float32)) / 255.0
    img_t = img_t * 2 - 1
    img_t = img_t.unsqueeze(0)

    return img_t


def create_corrupted_dataset(dataloader, corruption_types=None, severities=None):
    """
    Create corrupted versions of a dataset for robust evaluation.

    Args:
        dataloader: PyTorch DataLoader
        corruption_types: list of str, e.g. ['occlusion', 'noise', 'blur']
        severities: list of float, e.g. [0.2, 0.4, 0.6]

    Yields:
        (corrupted_images, labels, meta_dict)
    """
    if corruption_types is None:
        corruption_types = ['occlusion', 'noise', 'blur', 'erosion']
    if severities is None:
        severities = [0.2, 0.4, 0.6]

    for images, labels in dataloader:
        for ctype in corruption_types:
            for sev in severities:
                corrupted = torch.stack([
                    apply_corruption(img, ctype, sev) for img in images
                ])
                meta = {'corruption': ctype, 'severity': sev}
                yield corrupted, labels, meta


if __name__ == '__main__':
    print("Brain Decision Module loaded successfully.")
    print("Modules available:")
    print("  - PrototypeBank: build class prototypes from classifier weights")
    print("  - compute_attention_score: derive decision quality from attention")
    print("  - candidate_competition: Top-k reranking with multi-source fusion")
    print("  - reject_or_output: triple-condition reject mechanism")
    print("  - BrainDecision: main orchestrator")
    print("  - compute_metrics: evaluation metrics")
    print("  - format_decision_dashboard: text dashboard")
    print("  - plot_decision_dashboard_matplotlib: visualization")
    print("  - apply_corruption: image corruption for robust eval")
