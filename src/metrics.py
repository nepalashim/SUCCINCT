"""Evaluation metrics, matched to ResLysEmbed's reporting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, matthews_corrcoef, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, confusion_matrix,
)

ORDER = ["accuracy", "mcc", "auroc", "auprc", "precision", "recall", "specificity", "f1"]


def compute(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        # NOTE: on probabilities, not thresholded labels. ResLysEmbed's
        # published CV table reports (recall+specificity)/2 here instead,
        # so that column is not comparable to this one.
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def mcc_at_prior(y_true, y_prob, threshold: float, neg_per_pos: float) -> float:
    """MCC as it would read under a different class prior.

    The CV pool is balanced (1:1) but deployment is ~1:10.6 (the training
    proteins' true lysine ratio). Tuning a threshold on balanced data pushes
    it DOWN to buy recall, which is backwards for an imbalanced target --
    measured: it cost 0.013 test MCC. Reweighting the negatives to the
    deployment prior picks the threshold for the distribution the model will
    actually face, using only out-of-fold predictions.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = (np.asarray(y_prob).ravel() > threshold).astype(int)
    n_pos = max(int((y_true == 1).sum()), 1)
    n_neg = max(int((y_true == 0).sum()), 1)
    w_neg = neg_per_pos * n_pos / n_neg
    w = np.where(y_true == 0, w_neg, 1.0)
    return matthews_corrcoef(y_true, y_pred, sample_weight=w)


def balanced_acc(y_true, y_prob, threshold: float = 0.5) -> float:
    """What ResLysEmbed's CV table actually prints in its 'AUROC' column."""
    m = compute(y_true, y_prob, threshold)
    return (m["recall"] + m["specificity"]) / 2


def aggregate(fold_metrics: list[dict]) -> dict:
    """mean / std across folds."""
    return {
        k: (float(np.mean([m[k] for m in fold_metrics])),
            float(np.std([m[k] for m in fold_metrics])))
        for k in ORDER
    }


def fmt_table(rows: dict[str, dict], with_std: bool = True) -> str:
    """rows: {arm_name: aggregate_dict or plain metric dict}"""
    head = f"{'arm':<28}" + "".join(f"{k:>18}" for k in ORDER)
    lines = [head, "-" * len(head)]
    for name, m in rows.items():
        cells = []
        for k in ORDER:
            v = m[k]
            if isinstance(v, tuple):
                cells.append(f"{v[0]:.4f}±{v[1]:.3f}" if with_std else f"{v[0]:.4f}")
            else:
                cells.append(f"{v:.4f}")
        lines.append(f"{name:<28}" + "".join(f"{c:>18}" for c in cells))
    return "\n".join(lines)
