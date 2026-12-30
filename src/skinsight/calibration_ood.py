"""Confidence calibration and out-of-distribution (OOD) rejection utilities.

Implemented in pure Python + standard math so it runs anywhere (no heavy deps
required), and operates directly on model logits (N x C) and integer labels (N).

Provides:
  - Softmax & log-sum-exp helpers (numerically stable)
  - Negative Log-Likelihood (NLL) & Brier Score
  - Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)
  - Temperature Scaling optimizer (golden-section search over T > 0 on val set)
  - OOD scoring: Max Softmax Probability (MSP) and Energy Score
  - Exact rank-based AUROC & FPR@95%TPR for OOD detection
  - Selective prediction risk–coverage summary
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = [x / temperature for x in logits]
    lse = _logsumexp(scaled)
    return [math.exp(s - lse) for s in scaled]


def compute_nll(logits_list: Sequence[Sequence[float]], labels: Sequence[int], temperature: float = 1.0) -> float:
    total = 0.0
    for logits, y in zip(logits_list, labels):
        scaled = [x / temperature for x in logits]
        lse = _logsumexp(scaled)
        total += lse - scaled[y]
    return total / max(len(labels), 1)


def fit_temperature(
    val_logits: Sequence[Sequence[float]],
    val_labels: Sequence[int],
    t_min: float = 0.2,
    t_max: float = 5.0,
    iters: int = 36,
) -> float:
    """Fit scalar temperature T > 0 minimizing validation NLL via golden-section search."""
    if not val_logits or len(val_logits) != len(val_labels):
        raise ValueError("val_logits and val_labels must be non-empty and equal length")

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = t_min, t_max
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = compute_nll(val_logits, val_labels, c)
    fd = compute_nll(val_logits, val_labels, d)

    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = compute_nll(val_logits, val_labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = compute_nll(val_logits, val_labels, d)

    return round((a + b) / 2.0, 5)


def calibration_metrics(
    logits_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float = 1.0,
    n_bins: int = 15,
) -> Dict[str, object]:
    """Compute NLL, Brier score, ECE, MCE, and reliability-diagram bins."""
    n = len(labels)
    if n == 0:
        raise ValueError("Empty input")

    bins: List[List[Tuple[float, float]]] = [[] for _ in range(n_bins)]
    brier_sum = 0.0

    for logits, y in zip(logits_list, labels):
        probs = softmax(logits, temperature=temperature)
        conf = max(probs)
        pred = probs.index(conf)
        correct = 1.0 if pred == y else 0.0
        b_idx = min(int(conf * n_bins), n_bins - 1)
        bins[b_idx].append((conf, correct))
        brier_sum += sum((p - (1.0 if i == y else 0.0)) ** 2 for i, p in enumerate(probs))

    ece = 0.0
    mce = 0.0
    bin_table = []
    for i, items in enumerate(bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if not items:
            bin_table.append({"bin": f"[{lo:.2f},{hi:.2f})", "count": 0, "avg_conf": None, "accuracy": None})
            continue
        avg_conf = sum(c for c, _ in items) / len(items)
        acc = sum(ok for _, ok in items) / len(items)
        gap = abs(avg_conf - acc)
        ece += (len(items) / n) * gap
        mce = max(mce, gap)
        bin_table.append({
            "bin": f"[{lo:.2f},{hi:.2f})",
            "count": len(items),
            "avg_conf": round(avg_conf, 4),
            "accuracy": round(acc, 4),
        })

    return {
        "temperature": temperature,
        "nll": round(compute_nll(logits_list, labels, temperature), 5),
        "brier": round(brier_sum / n, 5),
        "ece": round(ece, 5),
        "mce": round(mce, 5),
        "bins": bin_table,
    }


def msp_id_score(logits: Sequence[float], temperature: float = 1.0) -> float:
    """In-distribution score using Max Softmax Probability (higher = more ID)."""
    return max(softmax(logits, temperature=temperature))


def energy_id_score(logits: Sequence[float], temperature: float = 1.0) -> float:
    """In-distribution Energy score: T * logsumexp(logits / T) (higher = more ID)."""
    scaled = [x / temperature for x in logits]
    return temperature * _logsumexp(scaled)


def ood_auroc_and_fpr95(id_scores: Sequence[float], ood_scores: Sequence[float]) -> Dict[str, float]:
    """Compute AUROC and FPR@95%TPR where higher score = more likely in-distribution."""
    if not id_scores or not ood_scores:
        raise ValueError("id_scores and ood_scores must both be non-empty")

    # Exact AUROC via Mann-Whitney U statistic
    combined = [(s, 1) for s in id_scores] + [(s, 0) for s in ood_scores]
    combined.sort(key=lambda pair: pair[0])
    n_pos = len(id_scores)
    n_neg = len(ood_scores)
    rank_sum_pos = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if combined[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    auroc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Threshold at 5th percentile of ID scores -> >= 95% TPR on ID
    sorted_id = sorted(id_scores)
    idx = max(0, int(math.floor(0.05 * len(sorted_id))))
    threshold = sorted_id[idx]
    fpr95 = sum(1 for s in ood_scores if s >= threshold) / n_neg

    return {
        "auroc": round(auroc, 5),
        "fpr_at_95_tpr": round(fpr95, 5),
        "id_threshold_95tpr": round(threshold, 5),
    }


def selective_risk_coverage(
    confidences: Sequence[float],
    correct_flags: Sequence[int],
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> List[Dict[str, float]]:
    """Compute error rate (risk) at target coverage levels when abstaining on low confidence."""
    n = len(confidences)
    if n == 0 or n != len(correct_flags):
        raise ValueError("confidences and correct_flags must be non-empty and equal length")
    ordered = sorted(zip(confidences, correct_flags), key=lambda p: p[0], reverse=True)
    out = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        kept = ordered[:k]
        acc = sum(ok for _, ok in kept) / k
        out.append({
            "coverage": round(k / n, 4),
            "threshold": round(kept[-1][0], 5),
            "accuracy": round(acc, 5),
            "risk": round(1.0 - acc, 5),
        })
    return out
