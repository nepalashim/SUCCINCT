"""Paired bootstrap on the independent test set.

ResLysEmbed reports no statistical testing anywhere, so differences of
~0.05 MCC are quoted without error bars. These are paired bootstrap
intervals over test sites: both models score the SAME resampled sites, so
the comparison controls for which sites happen to be easy.
"""

from __future__ import annotations

import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M                      # noqa: E402
from data import Data                    # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def load(tag: str, arm: str) -> dict:
    with open(os.path.join(RESULTS, f"{tag}.json")) as f:
        return json.load(f)[arm]


def paired_bootstrap(y, pa, pb, ta, tb, n_boot=5000, seed=4):
    """-> dict of metric -> (delta, lo, hi, p_two_sided) for B minus A."""
    rng = np.random.RandomState(seed)
    keys = ["mcc", "auroc", "auprc", "precision", "recall", "f1"]
    obs = {k: M.compute(y, pb, tb)[k] - M.compute(y, pa, ta)[k] for k in keys}
    draws = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        if y[i].sum() < 2 or (y[i] == 0).sum() < 2:
            continue
        ma, mb = M.compute(y[i], pa[i], ta), M.compute(y[i], pb[i], tb)
        for k in keys:
            draws[k].append(mb[k] - ma[k])
    out = {}
    for k in keys:
        d = np.array(draws[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out[k] = (obs[k], lo, hi, min(p, 1.0))
    return out


def main():
    d = Data()
    y = d.split("test")["y"]

    ref = load("F1_reference", "baseline_extracted")
    rec = load("F4_recovered", "baseline_extracted")
    tweak = load("N3_plus_recovered", "plus")
    mix = load("F2_layermix", "plus")

    comparisons = [
        ("recovered negatives  vs  reference",
         ref, 0.5, rec, 0.5),
        ("recovered + tweaks   vs  reference",
         ref, 0.5, tweak, 0.5),
        ("prior threshold      vs  reference @0.5",
         ref, 0.5, ref, ref["threshold"]),
        ("layer mix            vs  reference",
         ref, 0.5, mix, 0.5),
    ]

    for label, A, ta, B, tb in comparisons:
        pa = np.array(A["_probs"]["test"])
        pb = np.array(B["_probs"]["test"])
        r = paired_bootstrap(y, pa, pb, ta, tb)
        print(f"\n=== {label}")
        print(f"{'metric':<11}{'delta':>9}{'95% CI':>22}{'p':>9}")
        for k, (o, lo, hi, p) in r.items():
            star = "*" if (lo > 0 or hi < 0) else " "
            print(f"{k:<11}{o:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]{p:>9.4f} {star}")


if __name__ == "__main__":
    main()
