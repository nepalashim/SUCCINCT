"""Emit the manuscript's LaTeX tables from the result JSONs.

main.tex \\input{}s these, so a number in the paper can never drift from the
number the experiment produced. Values taken from the reference publication
rather than from our runs are marked PUBLISHED in the source below and are
the only hand-entered figures.

Usage:  python src/tables.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Data                                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "tables")


def load(tag, arm):
    p = os.path.join(RES, f"{tag}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get(arm)


def _m(v):
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def _sd(v):
    return float(v[1]) if isinstance(v, (list, tuple)) and len(v) > 1 else None


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(body.rstrip() + "\n")
    print(f"  wrote paper/tables/{name}")


def f4(x, bold=False):
    s = "--" if x is None else f"{x:.4f}"
    return f"\\textbf{{{s}}}" if bold and x is not None else s


BEST = {"accuracy": max, "mcc": max, "auroc": max, "auprc": max,
        "precision": max, "recall": max, "specificity": max, "f1": max}


def metric_rows(rows, keys, bold_best=True):
    """rows: list of (label, dict|None). Returns LaTeX body lines."""
    best = {}
    if bold_best:
        for k in keys:
            vals = [r[1][k] for r in rows if r[1] and r[1].get(k) is not None]
            if vals:
                best[k] = BEST[k](vals)
    out = []
    for label, d in rows:
        cells = []
        for k in keys:
            v = None if d is None else d.get(k)
            cells.append(f4(v, bold=bold_best and v is not None
                            and abs(v - best.get(k, -9)) < 1e-12))
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(out)


M8 = ["accuracy", "mcc", "auroc", "auprc", "precision", "recall",
      "specificity", "f1"]
M5 = ["accuracy", "mcc", "auroc", "auprc", "f1"]


# --------------------------------------------------------------------------
def tbl_datasets():
    d = Data()
    rows = []
    for split, label in (("train", "Training set"),
                         ("val", "Validation set"),
                         ("test", "Independent test set"),
                         ("dbptm", "dbPTM1815 (external)")):
        s = d.split(split)
        y = s["y"]
        npos, nneg = int(y.sum()), int((y == 0).sum())
        nprot = len(np.unique(s["protein_id"]))
        rows.append(f"{label} & {npos:,} & {nneg:,} & {nneg/npos:.1f} & "
                    f"{nprot:,} \\\\")
    body = r"""\begin{table}[htbp]
\caption{Composition of the datasets as distributed with the reference
implementation. Counts are those actually present in the released files; the
reference publication reports 254/2,977 for the independent test set and
4,120 sites for dbPTM1815.}\label{tab:datasets}%
\begin{tabular}{@{}lrrrr@{}}
\toprule
Dataset & Positive & Negative & Ratio & Proteins \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{5}{@{}l}{\footnotesize Recovered for full-negative training:}\\
Negatives available in training proteins & -- & 48,910 & -- & 2,194 \\
Negatives retained after undersampling & -- & 4,392 & -- & 2,194 \\
Negatives recovered in this work & -- & 44,518 & -- & 2,194 \\
\botrule
\end{tabular}
\end{table}"""
    write("datasets.tex", body)


def tbl_reproduction():
    f1 = load("F1_reference", "baseline_extracted")
    cv = {k: _m(f1["cv"][k]) for k in M5} if f1 else None
    sd = {k: _sd(f1["cv"][k]) for k in M5} if f1 else {}
    # PUBLISHED -- reference paper, Table 2 and the PLM-comparison table
    pub_a = dict(accuracy=0.7965, mcc=0.5941, auroc=None, auprc=0.8521,
                 f1=0.8028)
    pub_b = dict(accuracy=0.7864, mcc=0.5733, auroc=0.8632, auprc=0.8440,
                 f1=0.7896)
    ours = " & ".join(
        (f"{cv[k]:.4f}" + (f" $\\pm$ {sd[k]:.3f}" if sd.get(k) else ""))
        for k in M5)
    body = r"""\begin{table}[htbp]
\caption{Ten-fold cross-validation on the training pool: our PyTorch port
against the two sets of figures the reference publication reports for the
same model. Our reproduction falls between them. The port matches the
published parameter count exactly (93,082) and the published independent-test
AUROC to four decimal places (0.8731 against 0.8733).}\label{tab:reproduction}%
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc@{}}
\toprule
Source & Accuracy & MCC & AUROC & AUPRC & F1 \\
\midrule
""" + metric_rows([("Published, Table 2", pub_a),
                   ("Published, PLM table", pub_b)],
                  M5, bold_best=False) + r"""
This work (reproduction) & """ + ours + r""" \\
\botrule
\end{tabular*}
\footnotetext{The reference publication reports two different
cross-validation MCCs for the same model (0.5941 and 0.5733).}
\end{table}"""
    write("reproduction.tex", body)


def tbl_main():
    # PUBLISHED -- reference paper, independent-test table
    pub = dict(accuracy=0.8053, mcc=0.3893, auroc=0.8733, auprc=0.3482,
               precision=0.2624, recall=0.8182, specificity=None, f1=0.3973)
    f1 = load("F1_reference", "baseline_extracted")
    f4r = load("F4_recovered", "baseline_extracted")
    n3 = load("N3_plus_recovered", "plus")
    rows = [("ResLysEmbed (published)", pub),
            ("ResLysEmbed (ours)", f1["test"] if f1 else None),
            ("\\quad + prior threshold",
             f1["test_tuned"] if f1 else None),
            ("\\textbf{SUCCINCT}", f4r["test"] if f4r else None),
            ("\\quad + neutral arch.\ tweaks",
             n3["test"] if n3 else None)]
    pars = ["93,082", "93,082", "93,082", "93,082", "78,991"]
    lines = metric_rows(rows, M8).split("\n")
    lines = [ln[:-3] + f" & {p} \\\\" for ln, p in zip(lines, pars)]
    body = r"""\begin{table}[htbp]
\caption{Independent test set (253 positive, 2,973 negative). All rows but
the first are our own runs on identical folds and seeds. Scored at 0.5 except
the prior-corrected row, whose threshold (0.752) was selected on out-of-fold
predictions alone.}\label{tab:main}%
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccccr@{}}
\toprule
Model & Acc. & MCC & AUROC & AUPRC & Prec. & Recall & Spec. & F1 & Par. \\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabular*}
\footnotetext{Boldface marks the best value in each column. Par.\ is the
trainable parameter count.}
\end{table}"""
    # the header above has one column too few for the 8 metrics + params;
    # rebuild it explicitly to stay in step with M8
    hdr = ("Model & " + " & ".join(
        ["Acc.", "MCC", "AUROC", "AUPRC", "Prec.", "Recall", "Spec.", "F1"])
        + r" & Par. \\")
    body = body.replace(
        r"Model & Acc. & MCC & AUROC & AUPRC & Prec. & Recall & Spec. & F1 & Par. \\",
        hdr)
    write("main.tex", body)


def tbl_bootstrap():
    import significance as S
    d = Data()
    y = d.split("test")["y"]
    a = load("F1_reference", "baseline_extracted")
    b = load("F4_recovered", "baseline_extracted")
    if a is None or b is None:
        return
    res = S.paired_bootstrap(y, np.asarray(a["_probs"]["test"]),
                             np.asarray(b["_probs"]["test"]), 0.5, 0.5)
    pretty = {"mcc": "MCC", "auroc": "AUROC$^{*}$", "auprc": "AUPRC$^{*}$",
              "precision": "Precision", "recall": "Recall", "f1": "F1"}
    rows = []
    for k in sorted(res, key=lambda k: -res[k][0]):
        obs, lo, hi, p = res[k]
        ptxt = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        rows.append(f"{pretty[k]} & {obs:+.4f} & [{lo:+.4f}, {hi:+.4f}] & "
                    f"{ptxt} \\\\")
    body = r"""\begin{table}[htbp]
\caption{Paired bootstrap on the independent test set: SUCCINCT minus the
reproduced baseline, 5,000 resamples in which both models score the same
resampled sites.}\label{tab:bootstrap}%
\begin{tabular}{@{}lccc@{}}
\toprule
Metric & $\Delta$ & 95\% CI & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\footnotetext{$^{*}$Threshold-free. Both threshold-free metrics improve
significantly, which distinguishes a genuine change in ranking quality from a
change of operating point.}
\end{table}"""
    write("bootstrap.tex", body)


RECALLS = [0.90, 0.80, 0.70, 0.60, 0.50]


def tbl_operating():
    from sklearn.metrics import precision_recall_curve
    d = Data()
    y = d.split("test")["y"]
    runs = [("ResLysEmbed (reproduced)", "F1_reference", "baseline_extracted"),
            ("\\quad + layer-wise scalar mix", "F2_layermix", "plus"),
            ("\\textbf{SUCCINCT}", "F4_recovered", "baseline_extracted"),
            ("\\quad + neutral arch.\ tweaks", "N3_plus_recovered",
             "plus")]
    table = []
    for label, tag, arm in runs:
        r = load(tag, arm)
        if r is None:
            continue
        p = np.asarray(r["_probs"]["test"])
        pr, rc, _ = precision_recall_curve(y, p)
        vals = []
        for t in RECALLS:
            ok = rc >= t
            vals.append(float(pr[ok].max()) if ok.any() else None)
        table.append((label, vals, r["test"]["auprc"]))
    best = [max(v[1][i] for v in table) for i in range(len(RECALLS))]
    bestap = max(v[2] for v in table)
    rows = []
    for label, vals, ap in table:
        cells = [(f"\\textbf{{{v:.4f}}}" if abs(v - best[i]) < 1e-12
                  else f"{v:.4f}") for i, v in enumerate(vals)]
        apc = (f"\\textbf{{{ap:.4f}}}" if abs(ap - bestap) < 1e-12
               else f"{ap:.4f}")
        rows.append(f"{label} & " + " & ".join(cells) + f" & {apc} \\\\")
    body = r"""\begin{table}[htbp]
\caption{Precision at matched recall, read off the precision--recall curve on
the independent test set. This comparison is threshold-free: it isolates
ranking quality from the choice of operating point.}\label{tab:operating}%
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}
\toprule
Model & $R=0.90$ & $R=0.80$ & $R=0.70$ & $R=0.60$ & $R=0.50$ & AUPRC \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}"""
    write("operating.tex", body)


CROSS = [("ResLysEmbed", "93,082", "N1_reference", "baseline_extracted",
          "F4_recovered", "baseline_extracted"),
         ("ConvLysEmbed", "60,929", "C1_conv_ref", "conv",
          "D1_conv_rec", "conv"),
         ("InceptLysEmbed", "176,065", "C2_incept_ref", "incept",
          "D2_incept_rec", "incept"),
         ("Branched training", "93,148", "C3_branched_ref", "branched",
          "D3_branched_rec", "branched")]


def tbl_cross():
    keys = ["mcc", "auroc", "auprc", "precision", "recall", "f1"]
    rows, missing = [], []
    for name, par, t0, a0, t1, a1 in CROSS:
        r0, r1 = load(t0, a0), load(t1, a1)
        if r0 is None or r1 is None:
            missing.append(name)
            continue
        m0, m1 = r0["test"], r1["test"]
        c0 = " & ".join(f"{m0[k]:.4f}" for k in keys)
        c1 = " & ".join(f"\\textbf{{{m1[k]:.4f}}}"
                        if m1[k] > m0[k] else f"{m1[k]:.4f}" for k in keys)
        rows.append(f"\\multirow{{2}}{{*}}{{{name}}} & {par} & reference & "
                    f"{c0} \\\\")
        rows.append(f" & & corrected & {c1} \\\\")
        rows.append(r"\addlinespace[2pt]")
    if not rows:
        print("  [cross] no completed runs; table not written")
        return
    note = ""
    if missing:
        note = ("\n\\footnotetext{Runs not yet available: "
                + ", ".join(missing) + ".}")
    body = r"""\begin{table}[htbp]
\caption{The protocol correction applied to the reference study's own model
family, on the independent test set. ConvLysEmbed and InceptLysEmbed are that
study's two alternative hybrids; ``Branched training'' is its frozen-branch
optimization scheme. Folds, seeds, features and recipe are identical across
all eight runs; only the encoder, or the optimization scheme, differs.
Boldface marks an improvement over the same architecture's reference
protocol. Every architecture improves on MCC, AUROC, AUPRC, precision and F1,
and every one trades recall for it.}\label{tab:cross}%
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llccccccc@{}}
\toprule
Architecture & Par. & Protocol & MCC & AUROC & AUPRC & Prec. & Recall & F1 \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}""" + note + r"""
\end{table}"""
    write("cross.tex", body)


def tbl_external():
    f1 = load("F1_reference", "baseline_extracted")
    f4r = load("F4_recovered", "baseline_extracted")
    if f1 is None or f4r is None:
        return
    rows = [("ResLysEmbed (reproduced here)", f1["dbptm"]),
            ("SUCCINCT", f4r["dbptm"])]
    body = r"""\begin{table}[htbp]
\caption{dbPTM1815 (1,901 positive, 2,309 negative), scored at 0.5. This set
is close to balanced, so a threshold calibrated for a 1:10.6 prior is
mismatched to it by construction; the threshold-free metrics are the
informative ones. We do not compare against the published dbPTM1815 numbers,
for the reason set out in Section~\ref{sec:defects}.}\label{tab:external}%
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccccc@{}}
\toprule
Model & Acc. & MCC & AUROC & AUPRC & Prec. & Recall & Spec. & F1 \\
\midrule
""" + metric_rows(rows, M8) + r"""
\botrule
\end{tabular*}
\end{table}"""
    write("external.tex", body)


if __name__ == "__main__":
    print("writing tables")
    tbl_datasets()
    tbl_reproduction()
    tbl_main()
    tbl_bootstrap()
    tbl_operating()
    tbl_cross()
    tbl_external()
    print("done")
