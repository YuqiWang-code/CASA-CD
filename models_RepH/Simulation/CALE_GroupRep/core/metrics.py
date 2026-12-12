"""Tie-aware AP/AUROC with sklearn cross-check (R1 metrics)."""
from __future__ import annotations

import numpy as np

try:  # optional independent reference
    from sklearn.metrics import average_precision_score as _sk_ap
    from sklearn.metrics import roc_auc_score as _sk_auc
except Exception:  # pragma: no cover
    _sk_ap = _sk_auc = None


def _check(y):
    y = np.asarray(y).astype(int).ravel()
    if np.unique(y).size < 2:
        return y, False
    return y, True


def ap(scores, labels) -> float:
    """Non-interpolated Average Precision, tie-aware (sklearn definition)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    n_pos = int((y == 1).sum())
    n = int(y.size)
    if n_pos == 0:      # no positives: AP is not defined -> NA
        return float('nan')
    if n_pos == n:      # all positives: sklearn convention AP = 1
        return 1.0
    if np.unique(y).size < 2:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    s, y = s[order], y[order]
    n = y.size
    tp = np.cumsum(y)
    # equal scores form one threshold group: precision at the last index of each group
    starts = np.ones(n, dtype=bool)
    starts[1:] = s[1:] != s[:-1]
    last = np.ones(n, dtype=bool)
    last[:-1] = s[1:] != s[:-1]
    tp_last = tp[last]
    k_last = np.arange(1, n + 1)[last]
    prec = tp_last / k_last
    pos_in_group = np.add.reduceat(y, np.flatnonzero(starts))
    return float((prec * pos_in_group).sum() / y.sum())


def auroc(scores, labels) -> float:
    """Rank-based AUROC with average ranks for ties."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    r = np.empty(s.size, dtype=np.float64)
    r[order] = ranks
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ap_sk(scores, labels):
    if _sk_ap is None:
        return None
    return float(_sk_ap(np.asarray(labels), np.asarray(scores)))


def auroc_sk(scores, labels):
    if _sk_auc is None:
        return None
    return float(_sk_auc(np.asarray(labels), np.asarray(scores)))


def micro_ap_auroc(images) -> dict:
    """images: list of dict(name, scores, labels) -> pooled micro AP/AUROC."""
    s = np.concatenate([im['scores'] for im in images])
    y = np.concatenate([im['labels'] for im in images])
    return {'micro_ap': ap(s, y), 'micro_auroc': auroc(s, y),
            'n_images': len(images), 'n_sites': int(y.size), 'pos': int(y.sum())}


def macro_ap(images) -> dict:
    vals = [ap(im['scores'], im['labels']) for im in images if int(im['labels'].sum()) > 0]
    vals = [v for v in vals if not np.isnan(v)]
    return {'macro_ap_pos_images': float(np.mean(vals)) if vals else float('nan'),
            'n_pos_images': len(vals)}


def empty_image_stats(images, tau: float | None = None) -> dict:
    """Scores on images without any positive site (false-detection proxy)."""
    vals = [im['scores'] for im in images if int(im['labels'].sum()) == 0]
    if not vals:
        return {'n_empty': 0, 'mean_max': float('nan'), 'frac_above_tau': float('nan')}
    allv = np.concatenate(vals)
    out = {'n_empty': len(vals), 'mean_max': float(np.mean([v.max() for v in vals]))}
    if tau is not None:
        out['frac_above_tau'] = float((allv > tau).mean())
    return out
