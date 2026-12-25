"""Compare models at MATCHED recall, not at whatever threshold they land on.

Raw test tables mix two different things: how well a model ranks sites, and
where its threshold happens to sit. Precision-at-fixed-recall is read off
the precision-recall curve, so it compares ranking quality at operating
points a biologist would actually choose -- without tuning any threshold on
the test set.
"""

from __future__ import annotations

import json, os, sys
import numpy as np
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Data                    # noqa: E402
import metrics as M                      # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
RECALLS = [0.90, 0.80, 0.70, 0.60, 0.50]

ARMS = [
    ("reference (ResLysEmbed repro)", "F1_reference", "baseline_extracted"),
    ("+ layer mix",                   "F2_layermix", "plus"),
    ("+ recovered negatives",         "F4_recovered", "baseline_extracted"),
    ("+ recovered + arch tweaks",     "N3_plus_recovered", "plus"),
]


def load(tag, arm):
    with open(os.path.join(RESULTS, f"{tag}.json")) as f:
        return json.load(f)[arm]


def precision_at_recall(y, p, targets):
    pr, rc, th = precision_recall_curve(y, p)
    out = {}
    for t in targets:
        ok = rc >= t
        out[t] = float(pr[ok].max()) if ok.any() else float("nan")
    return out


def main():
    d = Data()
    for split in ["test", "dbptm"]:
        y = d.split(split)["y"]
        print(f"\n=== {split}: precision at fixed recall "
              f"({int(y.sum())} pos / {int((y==0).sum())} neg)")
        head = f"{'model':<30}" + "".join(f"{f'R={t:.2f}':>10}" for t in RECALLS)
        print(head + f"{'AUPRC':>10}")
        print("-" * len(head + f"{'AUPRC':>10}"))
        for label, tag, arm in ARMS:
            try:
                p = np.array(load(tag, arm)["_probs"][split])
            except (FileNotFoundError, KeyError):
                print(f"{label:<30}  (missing)")
                continue
            par = precision_at_recall(y, p, RECALLS)
            cells = "".join(f"{par[t]:>10.4f}" for t in RECALLS)
            print(f"{label:<30}{cells}"
                  f"{M.compute(y, p)['auprc']:>10.4f}")


if __name__ == "__main__":
    main()
