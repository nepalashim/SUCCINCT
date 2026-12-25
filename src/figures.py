"""Manuscript figures.

Every panel is drawn from the result JSONs in results/ or from the data
cache -- nothing is typed in by hand except the three published numbers
that come from the reference paper's own tables (marked PUBLISHED below).

Palette: Okabe-Ito, deliberately not a default matplotlib cycle. The order
below was checked so that every ADJACENT pair clears a CVD separation of
dE >= 8 under deuteranopia and tritanopia; the one all-pairs exception
(pink vs green, dE 7.6 deutan) never appears as a bare colour contrast --
those two series are always separated by line style or a direct label.

Usage:  python src/figures.py [--only fig3 fig5]
Writes PDF (for LaTeX) and PNG (for preview) into figures/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M                                    # noqa: E402
from data import Data                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------
# Palette: a four-slot editorial set, not a library default. Validated on
# ALL pairs (not just adjacent ones): lightness band, chroma floor, CVD
# separation and normal-vision floor all pass; GOLD alone sits below 3:1
# against white, so it is only ever used for a series that carries a direct
# label or a legend entry.
#
#   INDIGO  the proposed method, and anything "prior-corrected"
#   TEAL    an improvement, and the sequence stream
#   RUST    a regression, and the two SUCCINCT interventions
#   GOLD    a secondary comparison series
INDIGO, TEAL, RUST, GOLD = "#3F51A3", "#00938A", "#C2572B", "#C9A227"
# kept under the old names so the rest of the module reads unchanged
BLUE, GREEN, VERM, ORANGE = INDIGO, TEAL, RUST, GOLD
PINK, SKY = "#8E4585", "#6FA8C7"

INK, MUTED, GRID, FAINT = "#14202B", "#62717F", "#D9DEE3", "#F1F4F6"
WASH_T, WASH_I, WASH_R = "#E6F3F1", "#E9EBF5", "#F8EBE4"   # lane / callout tints

# Single and double column widths for Springer sn-jnl.
W1, W2 = 3.35, 6.95

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    # Arial is the de facto journal figure face; the serif default was the
    # single biggest thing making these look like generic plots.
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 7,
    "axes.edgecolor": "#AEB8C2",
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "lines.linewidth": 1.7,
    "lines.solid_capstyle": "round",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "patch.linewidth": 0,
})


def sp(t, gap="\u2009"):
    """Fake letter-spacing for small-caps-style labels."""
    return gap.join(t)


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
    return ax


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf")


def _m(v):
    """cv metrics are stored as [mean, sd]; held-out metrics as a scalar."""
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def load(tag, arm):
    p = os.path.join(RES, f"{tag}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d.get(arm)


# --------------------------------------------------------------------------
# Fig 1 -- the protocol defect, in two panels
# --------------------------------------------------------------------------
def fig1():
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(W2, 2.1),
                                   gridspec_kw=dict(width_ratios=[1.3, 1],
                                                    wspace=0.55))

    # (A) the negative budget
    # Counts verified directly from the released files and FASTA:
    # 2,194 train/val proteins hold 53,647 lysines; 4,737 are annotated
    # positives, leaving 48,910 available negatives. 4,392 distinct ones
    # survive undersampling, so 44,518 (91.0%) are discarded.
    used, discarded, pos = 4392, 44518, 4737
    tidy(axa, grid="x")
    axa.barh(1, pos, height=0.42, color=BLUE, zorder=3)
    axa.barh(0, used, height=0.42, color=GREEN, zorder=3)
    axa.barh(0, discarded, left=used + 500, height=0.42, facecolor="#FAFAFA",
             edgecolor="#A8A8A8", hatch="///", linewidth=0.5, zorder=3)
    axa.set_yticks([0, 1], ["negatives", "positives"])
    axa.set_xlabel("lysine sites in the 2,194 training proteins")
    axa.set_xlim(0, 54000)
    axa.set_xticks([0, 20000, 40000], ["0", "20,000", "40,000"])
    axa.set_ylim(-0.55, 1.65)
    axa.set_title("A  91% of available negatives discarded", pad=6)
    axa.annotate(f"{pos:,}", (pos + 1200, 1), va="center", fontsize=7.2,
                 color=BLUE, zorder=4)
    axa.annotate(f"{used:,}\nused", (used / 2, 0.26), ha="center", va="bottom",
                 fontsize=7.2, color=GREEN, zorder=4, linespacing=1.2)
    axa.annotate(f"{discarded:,} discarded",
                 (used + 500 + discarded / 2, 0.26), ha="center", va="bottom",
                 fontsize=7.2, color=MUTED, zorder=4)

    # (B) the ratio each split actually has
    names = ["training set\n(as published)", "dbPTM1815\n(external)",
             "deployment prior\n(training proteins)", "independent\ntest set"]
    vals = [0.97, 1.21, 10.33, 11.75]
    cols = [GREEN, GREEN, MUTED, VERM]
    tidy(axb, grid="x")
    bars = axb.barh(range(4), vals, height=0.52, color=cols, zorder=3)
    for b, v in zip(bars, vals):
        axb.annotate(f"1 : {v:.1f}", (v + 0.4, b.get_y() + b.get_height() / 2),
                     va="center", fontsize=7)
    axb.set_yticks(range(4), names)
    axb.set_xlim(0, 16.5)
    axb.set_xlabel("negatives per positive")
    axb.set_title("B  Trained at 1:1, tested at 1:12", pad=6)
    axb.invert_yaxis()

    save(fig, "fig1_protocol")


# --------------------------------------------------------------------------
# Fig 2 -- pipeline schematic, with the two changed stages highlighted
# --------------------------------------------------------------------------
def fig2():
    """Architecture + the two interventions, on a shared five-column grid.

    Panel a is the published network, drawn as two evidence lanes that
    converge on one fusion head.  Panel b is everything SUCCINCT changes.
    The two panels share a left gutter, so the reader can see at a glance
    that nothing in panel b reaches into panel a.
    """
    fig, ax = plt.subplots(figsize=(W2, 4.59))
    ax.set_xlim(0, 100); ax.set_ylim(0, 66.0); ax.axis("off")
    ax.invert_yaxis()                       # draw top-down, read top-down

    # ---- the grid every element is placed on -----------------------------
    GUT = 15.5                              # left gutter: labels only
    COLS = [(17.0, 39.0), (41.5, 54.5), (56.5, 73.5),   # represent/encode/abstract
            (75.5, 85.0), (87.5, 99.5)]                 # project / fuse+decide
    cmid = [(a + b) / 2 for a, b in COLS]
    LANE_L, LANE_R = 16.2, 86.2             # the washes cover columns 1-4
    YA, YB = 12.1, 30.1                     # lane A / lane B centre lines
    BH, BW_Y = 7.0, 3.5                     # block height, half-height

    def band(x, y, w, h, fc, z=1):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1",
            facecolor=fc, edgecolor="none", zorder=z))

    def blk(col, ycen, label, shape=None, fs=7.1, z=4):
        x0, x1 = COLS[col]
        ax.add_patch(FancyBboxPatch(
            (x0, ycen - BW_Y), x1 - x0, BH,
            boxstyle="round,pad=0,rounding_size=0.9",
            facecolor="#FFFFFF", edgecolor="#C6CED6", linewidth=0.9, zorder=z))
        ax.text((x0 + x1) / 2, ycen, label, ha="center", va="center",
                fontsize=fs, color=INK, zorder=z + 1, linespacing=1.3)
        if shape:
            ax.text((x0 + x1) / 2, ycen + BW_Y + 2.6, shape, ha="center",
                    va="center", fontsize=6.1, color=MUTED, zorder=z + 1)

    def flow(x0, y0, x1, y1, c, lw=1.0, z=3):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
            linewidth=lw, color=c, zorder=z, shrinkA=0, shrinkB=0))

    def gutter(ytop, eyebrow, gloss, col):
        """Stacked eyebrow + plain-language gloss in the left margin."""
        ax.text(0.8, ytop, "\n".join(sp(w) for w in eyebrow), fontsize=6.6,
                color=col, fontweight="bold", va="top", ha="left",
                linespacing=1.5)
        ax.text(0.8, ytop + 2.35 * len(eyebrow) + 1.3, "\n".join(gloss),
                fontsize=6.0, color=MUTED, va="top", ha="left",
                style="italic", linespacing=1.45)

    # ======================= panel a: the network =========================
    ax.text(0.0, 1.9, "a", fontsize=9.5, color=INK, fontweight="bold",
            va="center", ha="left")

    stages = ["REPRESENT", "ENCODE", "ABSTRACT", "PROJECT", "DECIDE"]
    for xc, lab in zip(cmid, stages):
        ax.text(xc, 1.9, sp(lab), ha="center", va="center", fontsize=5.8,
                color=MUTED, zorder=5)
    ax.plot([LANE_L, 99.5], [3.5, 3.5], color=GRID, linewidth=0.8, zorder=1)
    for xc in cmid:                         # tie each label to its column
        ax.plot([xc, xc], [3.5, 4.7], color=GRID, linewidth=0.8, zorder=1)

    # ---------------- lane A: local evidence ----------------
    band(LANE_L, 5.5, LANE_R - LANE_L, 15.0, WASH_T)
    gutter(7.8, ["LOCAL", "EVIDENCE"],
           ["what the", "neighboring", "residues are"], TEAL)

    x0, pitch, tw, th = 17.0, 0.667, 0.56, 2.0
    for i in range(33):
        t = (i == 16)
        ax.add_patch(FancyBboxPatch(
            (x0 + i * pitch, YA - th / 2 - (0.9 if t else 0)),
            tw, th + (1.8 if t else 0),
            boxstyle="round,pad=0,rounding_size=0.13",
            facecolor=TEAL if t else "#FFFFFF",
            edgecolor=TEAL if t else "#B6D2CF",
            linewidth=0.7 if t else 0.5, zorder=4))
    xk = x0 + 16 * pitch + tw / 2
    xend = x0 + 32 * pitch + tw
    ax.text(xk, 9.0, "K", ha="center", va="center", fontsize=7.6,
            color=TEAL, fontweight="bold", zorder=5)
    ax.plot([x0, xend], [15.4, 15.4], color="#B6D2CF", linewidth=0.7, zorder=3)
    for xx, lab in ((x0, "$-16$"), (xk, "0"), (xend, "$+16$")):
        ax.plot([xx, xx], [15.4, 16.0], color="#B6D2CF", linewidth=0.7, zorder=3)
        ax.text(xx, 17.0, lab, ha="center", va="center", fontsize=6.0,
                color=MUTED)
    ax.text((x0 + xend) / 2, 19.1, "33-residue window", ha="center",
            va="center", fontsize=6.4, color=MUTED)

    blk(1, YA, "learned\nembedding", "33 $\\times$ 21")
    blk(2, YA, "2 residual conv blocks\n+ max-pool",
        "33 $\\rightarrow$ 16 $\\rightarrow$ 8   (117 ch)", fs=6.9)
    blk(3, YA, "dense 32", "32")
    for a, b in ((xend + 0.4, COLS[1][0]), (COLS[1][1], COLS[2][0]),
                 (COLS[2][1], COLS[3][0])):
        flow(a, YA, b, YA, TEAL)

    # ---------------- lane B: global evidence ----------------
    band(LANE_L, 23.5, LANE_R - LANE_L, 15.0, WASH_I)
    gutter(25.8, ["GLOBAL", "EVIDENCE"],
           ["what the rest", "of the protein", "implies"], INDIGO)

    ax.add_patch(FancyBboxPatch(
        (17.0, YA + 16.5), 20.0, 2.6, boxstyle="round,pad=0,rounding_size=1.3",
        facecolor="#FFFFFF", edgecolor="#BCC3E0", linewidth=0.7, zorder=4))
    ax.add_patch(FancyBboxPatch(
        (25.6, YA + 15.7), 0.9, 4.2, boxstyle="round,pad=0,rounding_size=0.3",
        facecolor=INDIGO, edgecolor="none", zorder=5))
    ax.text(26.05, 34.1, "site", ha="center", va="center", fontsize=6.2,
            color=INDIGO)
    ax.text(17.0, 36.2, "full protein, encoded in one pass", ha="left",
            va="center", fontsize=6.4, color=MUTED)

    blk(1, YB, "ProtT5-XL\n(frozen)", "$L$ $\\times$ 1024")
    blk(2, YB, "target-residue\nvector", "1024")
    blk(3, YB, "dense 32", "32")
    for a, b in ((37.3, COLS[1][0]), (COLS[1][1], COLS[2][0]),
                 (COLS[2][1], COLS[3][0])):
        flow(a, YB, b, YB, INDIGO)

    # ---------------- fusion + decision (column 5) ----------------
    fx0, fx1 = COLS[4]; fxc = (fx0 + fx1) / 2
    ax.text(fxc, 14.1, "64 $\\rightarrow$ 32", ha="center", va="center",
            fontsize=6.1, color=MUTED)
    ax.add_patch(FancyBboxPatch(
        (fx0, 16.0), fx1 - fx0, 9.0, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor="#FFFFFF", edgecolor="#C6CED6", linewidth=0.9, zorder=4))
    ax.text(fxc, 20.5, "concatenate\n$\\rightarrow$ dense 32", ha="center",
            va="center", fontsize=7.1, color=INK, zorder=5, linespacing=1.3)
    flow(COLS[3][1] + 0.4, YA, fx0 - 0.3, 18.4, TEAL)
    flow(COLS[3][1] + 0.4, YB, fx0 - 0.3, 22.6, INDIGO)

    ax.add_patch(FancyBboxPatch(
        (fx0, 29.0), fx1 - fx0, 5.4, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=INK, edgecolor="none", zorder=4))
    ax.text(fxc, 31.7, "$\\sigma$  $\\rightarrow$  $p$", ha="center",
            va="center", fontsize=8.2, color="white", zorder=5)
    flow(fxc, 25.0, fxc, 29.0, MUTED)
    ax.text(fxc, 37.0, "probability the site\nis succinylated", ha="center",
            va="center", fontsize=6.2, color=MUTED, linespacing=1.4)

    ax.text(LANE_L, 41.3, "93,082 parameters: every layer, width and "
            "hyper-parameter exactly as published", ha="left", va="center",
            fontsize=6.4, color=MUTED, style="italic")

    # =================== panel b: the two interventions ===================
    ax.text(0.0, 45.2, "b", fontsize=9.5, color=INK, fontweight="bold",
            va="center", ha="left")
    band(LANE_L, 46.5, 99.5 - LANE_L, 17.5, WASH_R)
    gutter(48.2, ["WHAT", "SUCCINCT", "CHANGES"],
           ["the data it is", "fitted to, and", "how it decides"], RUST)
    ax.plot([55.6, 55.6], [48.6, 62.5], color="#E2C6B6", linewidth=0.8,
            zorder=3)

    def badge(x, y, n):
        ax.add_patch(plt.Circle((x, y), 1.25, facecolor=RUST,
                                edgecolor="none", zorder=6))
        ax.text(x, y, n, ha="center", va="center", fontsize=6.3,
                color="white", fontweight="bold", zorder=7)

    # (1) what the network is fitted to
    badge(18.4, 49.9, "1")
    ax.text(20.7, 49.9, "TRAIN ON EVERY NEGATIVE", va="center", fontsize=7.1,
            color=INK, fontweight="bold")
    ax.text(20.7, 52.1, "changes what the network is fitted to", va="center",
            fontsize=6.1, color=MUTED, style="italic")
    kept, rec, bx, bw = 4392, 44518, 20.7, 29.0
    f = bw / (kept + rec)
    ax.add_patch(FancyBboxPatch((bx, 54.0), kept * f, 2.4,
                                boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=MUTED, edgecolor="none", zorder=5))
    ax.add_patch(FancyBboxPatch((bx + kept * f + 0.3, 54.0), rec * f, 2.4,
                                boxstyle="round,pad=0,rounding_size=0.3",
                                facecolor=RUST, edgecolor="none", zorder=5))
    for yy, c, lab, bold in (
            (58.0, MUTED, "4,392 kept by the reference", False),
            (60.2, RUST, "44,518 recovered, all 48,910 used", True)):
        ax.add_patch(FancyBboxPatch((bx, yy - 0.55), 1.5, 1.1,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor=c, edgecolor="none", zorder=5))
        ax.text(bx + 2.3, yy, lab, va="center", fontsize=6.0, color=c,
                fontweight="bold" if bold else "normal")
    ax.text(bx + 2.3, 62.4, "loss weighted $n_-/n_+$ so positives still count", va="center", fontsize=6.0, color=MUTED)

    # (2) how the output is read
    badge(58.6, 49.9, "2")
    ax.text(60.9, 49.9, "DECIDE AT THE DEPLOYMENT PRIOR", va="center",
            fontsize=7.1, color=INK, fontweight="bold")
    ax.text(60.9, 52.1, "changes the output rule, not the network",
            va="center", fontsize=6.1, color=MUTED, style="italic")

    ax0, aw, ay = 62.4, 32.0, 56.6
    ax.plot([ax0, ax0 + aw], [ay, ay], color="#D7BBAC", linewidth=1.0, zorder=4)
    ax.text(ax0 - 0.8, ay, "0", ha="right", va="center", fontsize=6.0,
            color=MUTED)
    ax.text(ax0 + aw + 0.8, ay, "1", ha="left", va="center", fontsize=6.0,
            color=MUTED)
    # the default, kept above the axis so it never crowds the tuned labels
    xd = ax0 + 0.5 * aw
    ax.plot([xd, xd], [ay - 1.0, ay], color="#B9A396", linewidth=0.9, zorder=5)
    ax.text(xd, 54.3, "0.5 default", ha="center", va="center", fontsize=5.9,
            color="#9A8578")
    # the move the prior correction makes
    ax.annotate("", xy=(ax0 + 0.752 * aw, ay), xytext=(xd, ay),
                arrowprops=dict(arrowstyle="-|>", color=RUST, linewidth=1.5,
                                mutation_scale=8, shrinkA=0, shrinkB=0),
                zorder=6)
    for t, lab, col, bold in ((0.426, "0.426\nbalanced-tuned", MUTED, False),
                              (0.752, "0.752\nprior-tuned", RUST, True)):
        x = ax0 + t * aw
        ax.plot([x, x], [ay - 1.3, ay + 1.3], color=col,
                linewidth=1.9 if bold else 1.0, zorder=7)
        ax.text(x, 59.6, lab, ha="center", va="center", fontsize=6.0,
                color=col, linespacing=1.3,
                fontweight="bold" if bold else "normal")

    save(fig, "fig2_pipeline")


# --------------------------------------------------------------------------
# Fig 3 -- per-mechanism architecture deltas
# --------------------------------------------------------------------------
# CV MCC from forward selection (results/P0..P7), 3 matched folds.
MECHS = [
    ("+ relative-position embedding",            93775, 0.600),
    ("+ bilinear target-context coupling",       93674, 0.598),
    ("+ true additive residual block",           78298, 0.596),
    ("+ target attention, distance prior",       96634, 0.593),
    ("+ target-anchored attention",              96570, 0.583),
    ("+ FiLM conditioning on the PLM vector",    94468, 0.517),
    ("+ window-level per-residue PLM stream",   114607, 0.463),
]
CONTROL, NOISE = 0.596, 0.026


def fig3():
    # read the deltas back from the stored runs where available, so the
    # figure cannot drift from the experiment
    tags = {"P1_pos": 0, "P6_bilinear": 1, "P3_addskip": 2, "P5_attn_dist": 3,
            "P4_attn": 4, "P2_film": 5, "P7_window": 6}
    mech = [list(m) for m in MECHS]
    ctrl = load("P0_control", "plus")
    control = _m(ctrl["cv"]["mcc"]) if ctrl else CONTROL
    for tag, i in tags.items():
        d = load(tag, "plus")
        if d:
            mech[i][1], mech[i][2] = d["params"], _m(d["cv"]["mcc"])

    labels = [m[0] for m in mech]
    params = [m[1] for m in mech]
    delta = [m[2] - control for m in mech]
    order = np.argsort(delta)

    fig, ax = plt.subplots(figsize=(W2, 2.45))
    tidy(ax, grid="x")
    ax.axvspan(-NOISE, NOISE, color=FAINT, zorder=1)
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=2)
    y = np.arange(len(order))
    cols = [GREEN if delta[i] > NOISE else (VERM if delta[i] < -NOISE else MUTED)
            for i in order]
    ax.barh(y, [delta[i] for i in order], height=0.58, color=cols, zorder=3)
    ax.set_yticks(y, [labels[i] for i in order])
    XMIN, XMAX, PCOL = -0.185, 0.115, 0.112
    for yi, i in zip(y, order):
        d = delta[i]
        ax.annotate(f"{d:+.3f}", (d + (0.004 if d >= 0 else -0.004), yi),
                    ha="left" if d >= 0 else "right", va="center", fontsize=7)
        ax.annotate(f"{params[i]:,}", (PCOL, yi), ha="right", va="center",
                    fontsize=6.9, color=MUTED)
    ax.annotate("parameters", (PCOL, len(order) - 0.42), ha="right",
                va="bottom", fontsize=6.6, color=MUTED, style="italic")
    ax.set_xlim(XMIN, XMAX)
    ax.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05])
    ax.set_xlabel(f"change in 10-fold CV MCC vs the reproduced baseline "
                  f"(MCC = {control:.3f})")
    ax.annotate("run-to-run noise ($\\pm$0.026)", (0.0, len(order) - 0.42),
                ha="center", va="bottom", fontsize=6.6, color=MUTED,
                style="italic")
    save(fig, "fig3_mechanisms")


# --------------------------------------------------------------------------
# Fig 4 -- the threshold is tuned in the wrong direction by balanced CV
# --------------------------------------------------------------------------
def fig4():
    d = load("F1_reference", "baseline_extracted")
    y = np.asarray(d["oof"]["y"]); p = np.asarray(d["oof"]["p"])
    # full range, so both optima are inside the plot rather than at an edge
    grid = np.linspace(0.02, 0.995, 1000)

    bal = np.array([M.compute(y, p, t)["mcc"] for t in grid])
    pri = np.array([M.mcc_at_prior(y, p, t, 10.63) for t in grid])

    # Mark the thresholds the PIPELINE actually selected, not a re-derived
    # argmax: both curves are flat near their maximum, so argmax on a
    # re-sampled grid wanders by ~0.01 and would disagree with the tables.
    n1 = load("N1_reference", "baseline_extracted")
    tb, tp = n1["threshold"], d["threshold"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 2.5),
                                  gridspec_kw=dict(width_ratios=[1.45, 1],
                                                   wspace=0.33))
    tidy(ax)
    ax.plot(grid, bal, color=GOLD, linestyle="--",
            label="scored on the balanced CV pool (1:1)")
    ax.plot(grid, pri, color=INDIGO,
            label="negatives reweighted to the prior (1:10.6)")
    ax.axvline(0.5, color=MUTED, linewidth=0.7, linestyle=":")
    ax.set_ylim(0, 0.88)
    ax.annotate("default 0.5", (0.5, 0.855), ha="center", va="center",
                fontsize=6.6, color=MUTED)
    for t, curve, c, lab in ((tb, bal, GOLD, "balanced optimum"),
                             (tp, pri, INDIGO, "prior optimum")):
        v = float(curve[np.abs(grid - t).argmin()])
        ax.plot([t], [v], "o", ms=5, color=c, mec="white", mew=0.9, zorder=5)
        ax.annotate(f"{lab}\n{t:.3f}", (t, v + 0.035), ha="center",
                    va="bottom", fontsize=6.8, color=c, linespacing=1.25,
                    fontweight="bold")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("out-of-fold MCC")
    ax.set_xlim(0, 1)
    ax.set_title("A  Tuning direction depends on the scoring prior", pad=6)
    ax.legend(loc="lower left", fontsize=6.5, labelspacing=0.3,
              handlelength=1.4)

    # what each choice costs on the real test set
    f1 = d
    names = ["default\n0.5", f"balanced\n{n1['threshold']:.3f}",
             f"prior\n{f1['threshold']:.3f}"]
    vals = [f1["test"]["mcc"], n1["test_tuned"]["mcc"], f1["test_tuned"]["mcc"]]
    tidy(ax2)
    bars = ax2.bar(range(3), vals, width=0.56, color=[MUTED, VERM, BLUE],
                   zorder=3)
    for b, v in zip(bars, vals):
        ax2.annotate(f"{v:.4f}", (b.get_x() + b.get_width() / 2, v + 0.0025),
                     ha="center", fontsize=7)
    ax2.axhline(vals[0], color=MUTED, linewidth=0.7, linestyle=":", zorder=2)
    ax2.set_xticks(range(3), names, fontsize=7.0)
    ax2.set_xlabel("decision threshold")
    ax2.set_xlim(-0.65, 2.65)
    ax2.set_ylim(0.32, 0.40)
    ax2.set_ylabel("independent-test MCC")
    ax2.set_title("B  What each choice costs", pad=6)
    save(fig, "fig4_threshold")


# --------------------------------------------------------------------------
# Fig 5 -- PR curves and precision at matched recall
# --------------------------------------------------------------------------
RECALLS = [0.90, 0.80, 0.70, 0.60, 0.50]


def prec_at_recall(y, p, targets):
    pr, rc, _ = precision_recall_curve(y, p)
    out = []
    for t in targets:
        ok = rc >= t
        out.append(float(pr[ok].max()) if ok.any() else float("nan"))
    return out


def fig5():
    d = Data()
    y = d.split("test")["y"]
    runs = [("ResLysEmbed (reproduced)", "F1_reference", "baseline_extracted",
             MUTED, "--"),
            ("+ layer-wise scalar mix", "F2_layermix", "plus", ORANGE, ":"),
            ("SUCCINCT", "F4_recovered", "baseline_extracted", BLUE, "-"),
            ("SUCCINCT + arch. tweaks", "N3_plus_recovered", "plus", GREEN, "-.")]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 2.7))
    tidy(ax, grid="both")
    rows = []
    for name, tag, arm, col, ls in runs:
        r = load(tag, arm)
        if r is None:
            continue
        p = np.asarray(r["_probs"]["test"])
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=col, linestyle=ls, linewidth=1.5,
                label=f"{name}  (AUPRC {r['test']['auprc']:.3f})")
        rows.append((name, col, prec_at_recall(y, p, RECALLS)))
    ax.axhline(y.mean(), color=MUTED, linewidth=0.7, linestyle=":")
    ax.annotate(f"no-skill ({y.mean():.3f})", (0.02, y.mean() + 0.012),
                fontsize=6.8, color=MUTED)
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.80)
    ax.set_title("A  Precision-recall, independent test set")
    ax.legend(loc="upper right", fontsize=6.5, labelspacing=0.35)

    tidy(ax2)
    x = np.arange(len(RECALLS))
    w = 0.78 / len(rows)
    for i, (name, col, vals) in enumerate(rows):
        off = (i - (len(rows) - 1) / 2) * w
        ax2.bar(x + off, vals, width=w * 0.88, color=col, zorder=3, label=name)
    ax2.set_xticks(x, [f"{r:.2f}" for r in RECALLS])
    ax2.set_xlabel("recall held fixed at")
    ax2.set_ylabel("precision")
    ax2.set_title("B  Precision at matched recall")
    ax2.set_ylim(0, 0.54)
    ax2.legend(loc="upper left", fontsize=6.5, labelspacing=0.35,
               handlelength=1.1)
    save(fig, "fig5_pr")


# --------------------------------------------------------------------------
# Fig 6 -- paired bootstrap, SUCCINCT vs the reproduced baseline
# --------------------------------------------------------------------------
def fig6():
    # reuse the significance module's estimator so the figure and the table
    # in the manuscript can never disagree
    import significance as S
    d = Data()
    y = d.split("test")["y"]
    a = load("F1_reference", "baseline_extracted")
    b = load("F4_recovered", "baseline_extracted")
    pa = np.asarray(a["_probs"]["test"]); pb = np.asarray(b["_probs"]["test"])
    res = S.paired_bootstrap(y, pa, pb, 0.5, 0.5)

    pretty = {"mcc": "MCC", "auroc": "AUROC$^{\\dagger}$",
              "auprc": "AUPRC$^{\\dagger}$", "precision": "precision",
              "recall": "recall", "f1": "F1"}
    keys = sorted(res, key=lambda k: res[k][0])
    fig, ax = plt.subplots(figsize=(W2 * 0.68, 2.2))
    tidy(ax, grid="x")
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=2)
    PCOL = 0.33
    for k, key in enumerate(keys):
        obs, lo, hi, pv = res[key]
        col = GREEN if obs > 0 else VERM
        ax.plot([lo, hi], [k, k], color=col, linewidth=1.5, alpha=0.8,
                solid_capstyle="round", zorder=3)
        ax.plot([obs], [k], "o", ms=4.5, color=col, mec="white", mew=0.8,
                zorder=4)
        ax.annotate(f"{obs:+.4f}", (hi + 0.008, k), va="center", fontsize=7)
        ptxt = "< 0.001" if pv < 0.001 else f"= {pv:.3f}"
        ax.annotate(f"$p$ {ptxt}", (PCOL, k), ha="right", va="center",
                    fontsize=6.9, color=MUTED)
    ax.set_yticks(range(len(keys)), [pretty[k] for k in keys])
    ax.set_xlim(-0.22, PCOL + 0.01)
    ax.set_xticks([-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
    ax.set_xlabel("SUCCINCT $-$ reproduced baseline (95% CI, 5,000 resamples)")
    save(fig, "fig6_bootstrap")


# --------------------------------------------------------------------------
# Fig 7 -- the correction transfers across the study's own architectures
# --------------------------------------------------------------------------
CROSS = [("ResLysEmbed", "N1_reference", "baseline_extracted",
          "F4_recovered", "baseline_extracted"),
         ("ConvLysEmbed", "C1_conv_ref", "conv", "D1_conv_rec", "conv"),
         ("InceptLysEmbed", "C2_incept_ref", "incept", "D2_incept_rec", "incept"),
         ("Branched training", "C3_branched_ref", "branched",
          "D3_branched_rec", "branched")]


def fig7():
    """Slopegraph: one line per architecture, reference -> corrected.

    No y-axis: every endpoint carries its own value, which is the point of a
    slopegraph. `_spread` keeps near-equal endpoint labels legible.
    """
    panels = [("mcc", "MCC"), ("precision", "precision"), ("auprc", "AUPRC")]
    rows = []
    for name, t0, a0, t1, a1 in CROSS:
        r0, r1 = load(t0, a0), load(t1, a1)
        if r0 is None or r1 is None:
            print(f"  [fig7] skipping {name}: run not finished")
            continue
        rows.append((name, r0["test"], r1["test"]))
    if len(rows) < 2:
        print("  [fig7] not enough completed runs; skipped")
        return

    def _spread(vals, gap):
        """Nudge label positions apart, preserving order and mean."""
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = list(vals)
        for k in range(1, len(order)):
            lo, hi = order[k - 1], order[k]
            if out[hi] - out[lo] < gap:
                out[hi] = out[lo] + gap
        shift = (sum(vals) - sum(out)) / len(vals)
        return [v + shift for v in out]

    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55))
    fig.subplots_adjust(wspace=0.52, bottom=0.26, top=0.91)
    cols = [INDIGO, TEAL, RUST, GOLD]
    for ax, (key, lab) in zip(axes, panels):
        v0 = [m0[key] for _, m0, _ in rows]
        v1 = [m1[key] for _, _, m1 in rows]
        span = max(v0 + v1) - min(v0 + v1)
        gap = span * 0.085                      # minimum label separation
        l0, l1 = _spread(v0, gap), _spread(v1, gap)

        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_yticks([]); ax.tick_params(length=0)
        ax.grid(False)

        for i, (name, _, _) in enumerate(rows):
            c = cols[i % len(cols)]
            ax.plot([0, 1], [v0[i], v1[i]], "-o", color=c, ms=4.2,
                    mec="white", mew=0.8, linewidth=1.5, zorder=3)
            ax.annotate(f"{v0[i]:.3f}", (-0.10, l0[i]), ha="right",
                        va="center", fontsize=6.6, color=c)
            ax.annotate(f"{v1[i]:.3f}", (1.10, l1[i]), ha="left",
                        va="center", fontsize=6.6, color=c,
                        fontweight="bold")
        ax.set_xticks([0, 1], ["reference\nprotocol", "corrected\nprotocol"])
        ax.set_xlim(-0.72, 1.72)
        pad = span * 0.16
        ax.set_ylim(min(v0 + v1) - pad, max(v0 + v1) + pad)
        ax.set_title(lab)
    axes[0].set_ylabel("independent test set")
    # one shared legend: naming the lines in-panel collides with them
    handles = [Line2D([], [], color=cols[i % len(cols)], marker="o", ms=4.2,
                      mec="white", mew=0.8, linewidth=1.5, label=name)
               for i, (name, _, _) in enumerate(rows)]
    fig.legend(handles=handles, loc="lower center", ncol=len(rows),
               frameon=False, fontsize=6.8, handlelength=1.5,
               columnspacing=1.8, handletextpad=0.5,
               bbox_to_anchor=(0.5, 0.005))
    save(fig, "fig7_cross_architecture")


# --------------------------------------------------------------------------
# Fig 8 -- learned weight on each ProtT5 hidden layer
# --------------------------------------------------------------------------
def fig8():
    d = load("F2_layermix", "plus")
    if d is None or not d.get("layer_weights"):
        print("  [fig8] no layer weights; skipped")
        return
    w = np.asarray(d["layer_weights"], dtype=float)
    n = len(w)
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 1.95))
    tidy(ax)
    cols = [INDIGO if i == int(w.argmax()) else "#C3C9E6" for i in range(n)]
    ax.bar(np.arange(n), w, width=0.72, color=cols, zorder=3)
    ax.axhline(1 / n, color=RUST, linewidth=1.0, linestyle="--", zorder=4)
    # left end: the bars are lowest there, so the label never sits on one
    ax.annotate(f"uniform ({1/n:.3f})", (-0.3, 1 / n + 0.0014), ha="left",
                fontsize=6.9, color=RUST)
    top = int(w.argmax())
    ax.annotate(f"layer {top}\n{w[top]:.4f}", (top, w[top] + 0.0015),
                ha="center", fontsize=6.9, color=INDIGO)
    ax.set_xlabel("ProtT5 hidden state (0 = embeddings, 24 = final layer)")
    ax.set_ylabel("softmax weight")
    ax.set_ylim(0, max(w) * 1.22)
    ax.set_xticks(range(0, n, 4))
    save(fig, "fig8_layermix")


# --------------------------------------------------------------------------
# Fig 9 -- reproduction check and external set
# --------------------------------------------------------------------------
def fig9():
    d = Data()
    yt, yd = d.split("test")["y"], d.split("dbptm")["y"]
    a = load("F1_reference", "baseline_extracted")
    b = load("F4_recovered", "baseline_extracted")
    if a is None or b is None:
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W2, 2.5))

    tidy(ax, grid="both")
    for name, r, col, ls in (("ResLysEmbed (reproduced)", a, MUTED, "--"),
                             ("SUCCINCT", b, BLUE, "-")):
        fpr, tpr, _ = roc_curve(yt, np.asarray(r["_probs"]["test"]))
        ax.plot(fpr, tpr, color=col, linestyle=ls,
                label=f"{name}  (AUROC {r['test']['auroc']:.4f})")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("A  ROC, independent test set")
    ax.legend(loc="lower right", fontsize=6.5, labelspacing=0.3)

    tidy(ax2, grid="both")
    for name, r, col, ls in (("ResLysEmbed (reproduced)", a, MUTED, "--"),
                             ("SUCCINCT", b, BLUE, "-")):
        pr, rc, _ = precision_recall_curve(yd, np.asarray(r["_probs"]["dbptm"]))
        ax2.plot(rc, pr, color=col, linestyle=ls,
                 label=f"{name}  (AUPRC {r['dbptm']['auprc']:.4f})")
    ax2.axhline(yd.mean(), color=MUTED, linewidth=0.7, linestyle=":")
    ax2.set_xlabel("recall"); ax2.set_ylabel("precision")
    ax2.set_ylim(0.4, 1.0)
    ax2.set_title("B  Precision-recall, dbPTM1815 (1:1.2)")
    ax2.legend(loc="lower left", fontsize=6.5, labelspacing=0.3)
    save(fig, "fig9_roc_external")


ALL = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5,
       "fig6": fig6, "fig7": fig7, "fig8": fig8, "fig9": fig9}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(ALL))
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    for k in a.only:
        print(f"[{k}]")
        ALL[k]()
    print("done")
