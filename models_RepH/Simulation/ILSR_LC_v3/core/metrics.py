"""Metrics: tie-aware AP over continuous logits, fixed-threshold 0.5 scores."""
import numpy as np


def average_precision(scores, labels):
    """Tie-aware AP (all positives gathered, negatives included); labels in {0,1}."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64).ravel()
    s = s.ravel()
    order = np.argsort(-s, kind='mergesort')
    s, y = s[order], y[order]
    n_pos = y.sum()
    if n_pos == 0:
        return float('nan')
    n = y.size
    # average ranks for ties
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    pos_ranks = ranks[y == 1]
    tp = np.arange(1, len(pos_ranks) + 1)
    prec = tp / pos_ranks
    return float(prec.mean())


def fixed_scores(probs, labels):
    p = np.asarray(probs).ravel() > 0.5
    y = np.asarray(labels).ravel().astype(bool)
    tp = float((p & y).sum()); fp = float((p & ~y).sum()); fn = float((~p & y).sum()); tn = float((~p & ~y).sum())
    prec = tp / max(tp + fp, 1e-12); rec = tp / max(tp + fn, 1e-12)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    iou = tp / max(tp + fp + fn, 1e-12)
    oa = (tp + tn) / max(tp + fp + fn + tn, 1e-12)
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / max((tp + fp + fn + tn) ** 2, 1e-12)
    kappa = (oa - pe) / max(1 - pe, 1e-12)
    return dict(f1=f1, iou=iou, pr=prec, rec=rec, oa=oa, kappa=kappa)
