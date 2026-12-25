"""Matched-fold experiment runner.

Every arm sees identical folds (KFold(10, shuffle=True, random_state=4) over
train+val, exactly as ResLysEmbed does) and is additionally refit on the full
pool and scored on the two held-out sets. No early stopping anywhere: the
evaluation fold is never used to pick an epoch, so nothing leaks.
"""

from __future__ import annotations

import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Data                     # noqa: E402
from models import (ResLysEmbed, ResLysEmbedPlus, CAFELys, CAFELys2,
                    ConvLysEmbed, InceptLysEmbed, BranchedLysEmbed,
                    count_params)   # noqa: E402
import metrics as M                       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    # Without this, cuDNN picks non-deterministic conv algorithms and a
    # single fold swings by ~0.045 MCC between identical runs -- enough to
    # invert a config ranking. Measured, not assumed.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------
ARMS = {
    # faithful reproduction of the published model and recipe
    "baseline_faithful": dict(
        model="reslysembed", epochs=40, lr=1e-4, bs=64, opt="adam",
        wd=0.0, sched="none", whiten=False,
    ),
    # same model, modern recipe -- isolates how much of any gain is just
    # better optimisation rather than architecture
    "baseline_recipe": dict(
        model="reslysembed", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False,
    ),
    # new architecture, recipe held equal to baseline_recipe
    "cafelys": dict(
        model="cafelys", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False,
    ),
    # + PCA-whitened PLM features (fit on the training fold only)
    "cafelys_whiten": dict(
        model="cafelys", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=True,
    ),

    # baseline on OUR extraction, so held-out comparisons against v2 are
    # like-for-like on every split (see the plm_source note in run_arm)
    "baseline_extracted": dict(
        model="reslysembed", epochs=40, lr=1e-4, bs=64, opt="adam",
        wd=0.0, sched="none", whiten=False, plm_source="extracted",
    ),

    # forward selection: baseline + one mechanism at a time. All switches
    # off == the faithful baseline, so each arm is a clean single delta.
    "plus": dict(
        model="plus", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False, plm_source="extracted",
    ),

    # ---- v2: per-residue PLM embeddings for the whole 33-residue window ----
    "cafelys2": dict(
        model="cafelys2", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False, plm_kind="prott5",
    ),
    # ablations isolating each v2 mechanism
    "cafelys2_nobias": dict(            # flat attention (no distance prior)
        model="cafelys2", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False, use_bias=False,
    ),
    "cafelys2_nobilinear": dict(        # no target-context coupling
        model="cafelys2", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False, use_bilinear=False,
    ),
    "cafelys2_notok": dict(             # PLM stream only, no learned tokens
        model="cafelys2", epochs=60, lr=3e-4, bs=64, opt="adamw",
        wd=0.01, sched="cosine", whiten=False, use_tok=False,
    ),
    # ---- comparator architectures, for the cross-architecture protocol test ----
    # Same data, same folds, same recipe as baseline_faithful; only the
    # sequence encoder (or, for "branched", the optimisation scheme) differs.
    "conv": dict(
        model="convlysembed", epochs=40, lr=1e-4, bs=64, opt="adam",
        wd=0.0, sched="none", whiten=False, plm_source="extracted",
    ),
    "incept": dict(
        model="inceptlysembed", epochs=40, lr=1e-4, bs=64, opt="adam",
        wd=0.0, sched="none", whiten=False, plm_source="extracted",
    ),
    "branched": dict(
        model="branched", epochs=40, lr=1e-4, bs=64, opt="adam",
        wd=0.0, sched="none", whiten=False, plm_source="extracted",
    ),
}

V1_KEYS = {"d_model", "dropout", "n_heads", "n_queries", "readout",
           "flat_ch", "dilations", "use_window"}
V2_KEYS = {"d_model", "dropout", "n_heads", "n_queries", "flat_ch",
           "dilations", "bil_rank", "use_tok", "use_bias", "use_bilinear"}
PLUS_KEYS = {"dropout", "use_pos", "use_film", "use_addskip", "use_attn",
             "use_dist", "use_bilinear", "use_window", "d_attn", "n_heads",
             "bil_rank", "n_layers"}


def build(cfg: dict, plm_dim: int, win_dim: int | None = None) -> nn.Module:
    if cfg["model"] == "reslysembed":
        return ResLysEmbed(plm_dim=plm_dim,
                           dropout=cfg.get("dropout", 0.3)).to(DEV)
    if cfg["model"] == "convlysembed":
        return ConvLysEmbed(plm_dim=plm_dim,
                            dropout=cfg.get("dropout", 0.3)).to(DEV)
    if cfg["model"] == "inceptlysembed":
        return InceptLysEmbed(plm_dim=plm_dim,
                              dropout=cfg.get("dropout", 0.3)).to(DEV)
    if cfg["model"] == "branched":
        return BranchedLysEmbed(plm_dim=plm_dim,
                                dropout=cfg.get("dropout", 0.3)).to(DEV)
    if cfg["model"] == "plus":
        kw = {k: v for k, v in cfg.items() if k in PLUS_KEYS}
        return ResLysEmbedPlus(plm_dim=plm_dim, win_dim=win_dim, **kw).to(DEV)
    if cfg["model"] == "cafelys":
        kw = {k: v for k, v in cfg.items() if k in V1_KEYS}
        return CAFELys(plm_dim=plm_dim, **kw).to(DEV)
    if cfg["model"] == "cafelys2":
        kw = {k: v for k, v in cfg.items() if k in V2_KEYS}
        return CAFELys2(plm_dim=plm_dim, win_dim=win_dim, **kw).to(DEV)
    raise ValueError(cfg["model"])


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    """--override lr=1e-3 d_model=128 readout=hybrid"""
    cfg = dict(cfg)
    for p in pairs:
        k, _, v = p.partition("=")
        if k == "dilations":
            cfg[k] = tuple(int(x) for x in v.split(","))
        elif k in {"readout", "model", "opt", "sched", "plm_kind",
                   "plm_source", "pos_weight", "extra_kind", "plm_layers"}:
            cfg[k] = v
        elif k in {"whiten", "use_window", "use_tok", "use_bias",
                   "use_bilinear", "plm_from_window", "win_stream",
                   "use_pos", "use_film", "use_addskip", "use_attn",
                   "use_dist", "extra_strict"}:
            cfg[k] = v.lower() in {"1", "true", "yes"}
        elif k in {"epochs", "bs", "d_model", "n_heads", "n_queries",
                   "flat_ch", "n_comp", "bil_rank", "d_attn", "extra_neg"}:
            cfg[k] = int(v)
        else:
            cfg[k] = float(v)
    return cfg


# --------------------------------------------------------------------------
# train / predict
# --------------------------------------------------------------------------
def _batch(arr, idx, dtype):
    """Move only the batch to the GPU.

    The 33x1024 window tensors are 632 MB for the CV pool in fp16, so
    staging the whole split on an 8 GB card does not fit alongside the
    model once ESM-C (1152-d) is in play.
    """
    if arr is None:
        return None
    return torch.as_tensor(arr[idx], dtype=dtype, device=DEV)


def fit(model, tok, plm, y, cfg, seed: int, win=None, pos_weight=None):
    set_seed(seed)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=DEV)

    if cfg["opt"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    n, bs, ep = len(y), cfg["bs"], cfg["epochs"]
    steps = ep * max(1, (n + bs - 1) // bs)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
             if cfg["sched"] == "cosine" else None)
    # With the recovered negatives the training set is ~1:10, so without a
    # positive weight the model drifts to the majority class and MCC at a
    # fixed 0.5 threshold collapses.
    pw = (torch.tensor([pos_weight], dtype=torch.float32, device=DEV)
          if pos_weight else None)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    model.train()
    g = torch.Generator().manual_seed(seed)
    for _ in range(ep):
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            out = model(_batch(tok, idx, torch.long),
                        _batch(plm, idx, torch.float32),
                        _batch(win, idx, torch.float32)) if win is not None \
                else model(_batch(tok, idx, torch.long),
                           _batch(plm, idx, torch.float32))
            loss = lossf(out, y_t[torch.as_tensor(idx, device=DEV)])
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
    return model


def fit_model(model, tok, plm, y, cfg, seed: int, win=None, pos_weight=None):
    """Dispatch to the ordinary loop, or to the three-phase branched one.

    Phase 1 and 2 train each stream against the label on its own; phase 3
    freezes both and trains only the fusion head. A fresh optimiser is built
    per phase (as in the Keras original, where each `.fit` call is separate),
    and parameters with no gradient in a phase are skipped by the optimiser,
    so the frozen streams genuinely do not move.
    """
    if not getattr(model, "two_stage", False):
        return fit(model, tok, plm, y, cfg, seed, win=win, pos_weight=pos_weight)
    for phase, stage in enumerate(("seq", "plm", "joint")):
        if stage == "joint":
            model.freeze_branches()
        model.stage = stage
        fit(model, tok, plm, y, cfg, seed + phase, win=None, pos_weight=pos_weight)
    return model


@torch.no_grad()
def predict(model, tok, plm, win=None, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(tok), bs):
        idx = np.arange(i, min(i + bs, len(tok)))
        o = model(_batch(tok, idx, torch.long),
                  _batch(plm, idx, torch.float32),
                  _batch(win, idx, torch.float32)) if win is not None \
            else model(_batch(tok, idx, torch.long),
                       _batch(plm, idx, torch.float32))
        out.append(torch.sigmoid(o).cpu().numpy())
    return np.concatenate(out)


def whiten_fit(X: np.ndarray, n_comp: int = 256):
    pca = PCA(n_components=min(n_comp, *X.shape), whiten=True, random_state=4)
    pca.fit(X)
    return pca


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------
def run_arm(name: str, cfg: dict, d: Data, seeds: list[int], quick: int = 0) -> dict:
    pool = d.cv_pool()
    test, dbptm = d.split("test"), d.split("dbptm")
    tok, plm, y = pool["tok"], pool["plm"], pool["y"]

    # `win_stream=False` feeds the v2 head the target residue's vector only,
    # with no per-residue window -- the control that isolates how much of any
    # gain comes from the representation rather than from the new head.
    need_win = (cfg["model"] == "cafelys2"
                or (cfg["model"] == "plus" and cfg.get("use_window", False)))
    win_pool = win_test = win_db = None
    win_dim = None

    # `plm_source=extracted` uses our own uniform extraction for ALL splits.
    # This matters: the shipped train/test vectors are full-protein ProtT5
    # target embeddings (we reproduce them at cosine 0.991), but the shipped
    # dbPTM1815 vectors are not the same quantity (cosine 0.26, and not a
    # permutation or a mean-pool either). Mixing them would hand the baseline
    # an unfair dbPTM penalty, so every arm in a comparison must use one source.
    if need_win or cfg.get("plm_source", "shipped") == "extracted":
        d.attach_window(cfg.get("plm_kind", "prott5"))
        plm = np.concatenate([d.target_from_window("train"),
                              d.target_from_window("val")]).astype(np.float32)
        test = dict(test, plm=d.target_from_window("test").astype(np.float32))
        dbptm = dict(dbptm, plm=d.target_from_window("dbptm").astype(np.float32))

    if need_win and cfg.get("win_stream", True):
        win_pool = d.window_pool()
        win_test, win_db = d.window("test"), d.window("dbptm")
        win_dim = win_pool.shape[-1]
    else:
        need_win = False

    kf = KFold(n_splits=10, shuffle=True, random_state=4)
    folds = list(kf.split(tok))
    if quick:
        folds = folds[:quick]

    if cfg.get("plm_layers") and cfg.get("extra_neg"):
        raise SystemExit(
            "plm_layers + extra_neg not supported: the recovered-negative "
            "file is target-only (N, d) while layer features are (N, L, d). "
            "Re-extract with --layers --extra-negatives to combine them.")

    # ---- layer-wise PLM features for ScalarMix -------------------------
    if cfg.get("plm_layers"):
        n_lay = d.attach_layers(cfg["plm_layers"])
        cfg = dict(cfg, n_layers=n_lay, whiten=False)   # whitening needs 2-D
        plm = d.layers_pool()
        test = dict(test, plm=d.layers("test"))
        dbptm = dict(dbptm, plm=d.layers("dbptm"))
        print(f"  layer mix over {n_lay} hidden states, dim {plm.shape[-1]}",
              flush=True)

    # ---- recovered negatives (training only; eval folds are untouched) ----
    extra = None
    if cfg.get("extra_neg", 0):
        extra = d.attach_extra(cfg.get("extra_kind", "prott5_all"))
        # take main-split vectors from the same extraction as the extras
        plm = np.concatenate([d.extra_main_target("train"),
                              d.extra_main_target("val")]).astype(np.float32)
        test = dict(test, plm=d.extra_main_target("test").astype(np.float32))
        dbptm = dict(dbptm, plm=d.extra_main_target("dbptm").astype(np.float32))
        print(f"  extra negatives available: {len(extra['y'])}", flush=True)

    fold_metrics, t0 = [], time.time()
    oof_p, oof_y, fold0_mix = [], [], None
    for fi, (tr, va) in enumerate(folds):
        tr_tok, tr_plm, tr_y = tok[tr], plm[tr], y[tr]
        tr_win = win_pool[tr] if need_win else None

        if extra is not None:
            keep = np.ones(len(extra["y"]), dtype=bool)
            if cfg.get("extra_strict", True):
                # Strict: drop extras from any protein appearing in the
                # evaluation fold. Their own split is site-level, so proteins
                # already straddle folds; this keeps the augmentation from
                # adding any further exposure to held-out proteins.
                va_prot = set(pool["protein_id"][va].tolist())
                keep &= ~np.isin(extra["protein_id"], list(va_prot))
            idx = np.flatnonzero(keep)
            cap = cfg.get("extra_neg", 0)
            if 0 < cap < len(idx):
                idx = np.random.RandomState(4 + fi).choice(idx, int(cap), False)
            tr_tok = np.concatenate([tr_tok, extra["tok"][idx]])
            tr_plm = np.concatenate([tr_plm, extra["plm"][idx]])
            tr_y = np.concatenate([tr_y, extra["y"][idx]])
            if fi == 0:
                print(f"  fold0 train: {len(tr_y)} rows "
                      f"({int(tr_y.sum())} pos / {int((tr_y==0).sum())} neg), "
                      f"+{len(idx)} recovered", flush=True)

        Xtr_plm, Xva_plm = tr_plm, plm[va]
        if cfg["whiten"]:
            pca = whiten_fit(Xtr_plm, cfg.get("n_comp", 256))   # train fold only
            Xtr_plm, Xva_plm = pca.transform(Xtr_plm), pca.transform(Xva_plm)

        pw = None
        if cfg.get("pos_weight") == "auto":
            pw = float((tr_y == 0).sum() / max(tr_y.sum(), 1))

        m = build(cfg, Xtr_plm.shape[-1], win_dim)
        fit_model(m, tr_tok, Xtr_plm, tr_y, cfg, seed=4 + fi,
            win=tr_win, pos_weight=pw)
        if fi == 0 and getattr(m, "mix", None) is not None:
            w = m.mix.weights()
            top = np.argsort(-w)[:5]
            print(f"  [{name}] layer weights: top5="
                  f"{[(int(i), round(float(w[i]), 4)) for i in top]}  "
                  f"last-layer={w[-1]:.4f}  uniform={1/len(w):.4f}", flush=True)
            fold0_mix = w.tolist()

        p_va = predict(m, tok[va], Xva_plm,
                       win_pool[va] if need_win else None)
        oof_p.append(p_va); oof_y.append(y[va])
        mm = M.compute(y[va], p_va)
        fold_metrics.append(mm)
        print(f"  [{name}] fold {fi}: MCC={mm['mcc']:.4f} "
              f"AUROC={mm['auroc']:.4f} F1={mm['f1']:.4f}", flush=True)

    cv = M.aggregate(fold_metrics)

    # Threshold chosen on OUT-OF-FOLD CV predictions only, never on the
    # held-out sets. ResLysEmbed scores everything at a blind 0.5 on a
    # 1:11.7 test set, which is a large part of why precision reads 0.26.
    # The deployment prior is the TRAINING
    # proteins' own lysine ratio -- 4,737 positives among 48,910 negatives,
    # so no test information is used, only out-of-fold predictions.
    thr = 0.5
    # 10.63 is the value every run in the paper used. The exact ratio is
    # 48,910/4,737 = 10.325; re-selecting at 10.325 on the grid below
    # returns an identical threshold (0.7520 reference, 0.5360 recovered),
    # and so does 11.75, so nothing turns on the difference and the runs
    # are left as they were.
    prior = cfg.get("thr_prior", 10.63)
    if oof_p:
        yo, po = np.concatenate(oof_y), np.concatenate(oof_p)
        grid = np.unique(np.quantile(po, np.linspace(0.50, 0.999, 250)))
        thr = float(max(grid, key=lambda t: M.mcc_at_prior(yo, po, t, prior)))
        print(f"  [{name}] prior-tuned threshold = {thr:.4f}  "
              f"(oof MCC@prior {M.mcc_at_prior(yo, po, thr, prior):.4f} "
              f"vs {M.mcc_at_prior(yo, po, 0.5, prior):.4f} at 0.5)", flush=True)

    # held-out sets: refit on the full pool, average probabilities over seeds
    held = {}
    if not quick:
        tok_tr, plm_tr, y_tr, win_tr = tok, plm, y, win_pool
        if extra is not None:
            idx = np.arange(len(extra["y"]))
            cap = cfg.get("extra_neg", 0)
            if 0 < cap < len(idx):
                idx = np.random.RandomState(4).choice(idx, int(cap), False)
            tok_tr = np.concatenate([tok_tr, extra["tok"][idx]])
            plm_tr = np.concatenate([plm_tr, extra["plm"][idx]])
            y_tr = np.concatenate([y_tr, extra["y"][idx]])

        plm_te, plm_db = test["plm"], dbptm["plm"]
        if cfg["whiten"]:
            pca = whiten_fit(plm_tr, cfg.get("n_comp", 256))
            plm_tr = pca.transform(plm_tr)
            plm_te, plm_db = pca.transform(plm_te), pca.transform(plm_db)

        pw = (float((y_tr == 0).sum() / max(y_tr.sum(), 1))
              if cfg.get("pos_weight") == "auto" else None)
        pt, pd_ = [], []
        for s in seeds:
            m = build(cfg, plm_tr.shape[-1], win_dim)
            fit_model(m, tok_tr, plm_tr, y_tr, cfg, seed=s, win=win_tr, pos_weight=pw)
            pt.append(predict(m, test["tok"], plm_te, win_test))
            pd_.append(predict(m, dbptm["tok"], plm_db, win_db))
        p_te, p_db = np.mean(pt, axis=0), np.mean(pd_, axis=0)
        held["test"] = M.compute(test["y"], p_te)
        held["dbptm"] = M.compute(dbptm["y"], p_db)
        held["test_tuned"] = M.compute(test["y"], p_te, thr)
        held["dbptm_tuned"] = M.compute(dbptm["y"], p_db, thr)
        held["threshold"] = thr
        held["_probs"] = {"test": p_te.tolist(), "dbptm": p_db.tolist()}

    n_par = count_params(build(
        cfg, plm.shape[-1] if not cfg["whiten"] else cfg.get("n_comp", 256),
        win_dim))
    print(f"  [{name}] done in {time.time()-t0:.0f}s  params={n_par:,}\n", flush=True)
    # keep out-of-fold predictions so a threshold can be re-derived later
    # without paying for another 10-fold fit
    oof = ({"y": np.concatenate(oof_y).tolist(),
            "p": np.concatenate(oof_p).tolist()} if oof_p else {})
    return {"cv": cv, "params": n_par, "folds": fold_metrics,
            "threshold": thr, "oof": oof, "layer_weights": fold0_mix, **held}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[4, 5, 6])
    ap.add_argument("--quick", type=int, default=0,
                    help="run only N folds and skip held-out sets")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--override", nargs="*", default=[],
                    help="cfg patches applied to every arm, e.g. d_model=128")
    a = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    print(f"device={DEV}  "
          f"{torch.cuda.get_device_name(0) if DEV.type=='cuda' else ''}\n")
    d = Data()

    out = {}
    for name in a.arms:
        cfg = apply_overrides(ARMS[name], a.override)
        print(f"=== {name} ===  {cfg}", flush=True)
        out[name] = run_arm(name, cfg, d, a.seeds, a.quick)
        out[name]["cfg"] = {k: list(v) if isinstance(v, tuple) else v
                            for k, v in cfg.items()}

    print("\n### 10-fold CV (train+val pool)")
    print(M.fmt_table({k: v["cv"] for k, v in out.items()}))
    if not a.quick:
        print("\n### Independent test set (253 pos / 2,973 neg) @ 0.5")
        print(M.fmt_table({k: v["test"] for k, v in out.items()}, with_std=False))
        print("\n### Independent test set @ CV-tuned threshold")
        print(M.fmt_table({f"{k} (t={v['threshold']:.3f})": v["test_tuned"]
                           for k, v in out.items()}, with_std=False))
        print("\n### dbPTM1815 (external) @ 0.5")
        print(M.fmt_table({k: v["dbptm"] for k, v in out.items()}, with_std=False))
        print("\n### dbPTM1815 @ CV-tuned threshold")
        print(M.fmt_table({f"{k} (t={v['threshold']:.3f})": v["dbptm_tuned"]
                           for k, v in out.items()}, with_std=False))

    p = os.path.join(RESULTS, f"{a.tag}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
