"""Data loading for SUCCINCT.

Reads the ResLysEmbed CSVs once, caches to .npz. Everything downstream
uses the cache so no experiment pays the CSV parsing cost twice.

Layout of the source CSVs (ResLysEmbed/Embeddings/Prot_t5/*.csv):
    protein_id, site, embedding, label, sequence, PSSM
where `embedding` is 1024 space-separated floats (ProtT5 vector of the
TARGET lysine only) and `sequence` is the 33-residue window.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# Where the ResLysEmbed release is unpacked. Override with the environment
# variable so a clone of this repository does not have to edit source to run.
RES = os.environ.get("SUCCINCT_RESLYSEMBED", r"C:\Research-Personal\ResLysEmbed")
EMB = os.path.join(RES, "Embeddings", "Prot_t5")
DBPTM = os.path.join(RES, "Revision", "DbPtm", "Test", "dbptm_benchmark_filtered.csv")

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# ResLysEmbed's vocabulary and ordering. Index 20 is the '-' pad used at
# protein termini. Keep this exact ordering: the baseline port depends on it.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY-"
AA_TO_INT = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
VOCAB = len(AMINO_ACIDS)          # 21
WINDOW = 33
TARGET_IDX = WINDOW // 2          # 16


def _parse_vec(s: str) -> np.ndarray:
    """Parse a stored vector.

    The train/val/test CSVs store space-separated floats; the dbPTM1815 CSV
    stores a comma-separated Python list repr. Handle both.
    """
    s = s.strip().strip("[]")
    sep = "," if "," in s else " "
    return np.fromstring(s, sep=sep, dtype=np.float32)


def _encode_seqs(seqs, report: str = "") -> np.ndarray:
    """Encode 33-mers with ResLysEmbed's 21-token vocabulary.

    That vocabulary has no slot for 'X' (or other non-standard residues).
    The shipped balanced subset happens to contain none, but the recovered
    negatives do, so unknown residues map to the pad token -- "position
    carries no usable identity", which is what padding already means.
    """
    out = np.empty((len(seqs), WINDOW), dtype=np.int64)
    pad = AA_TO_INT["-"]
    unknown, rows = 0, 0
    for i, s in enumerate(seqs):
        if len(s) != WINDOW:
            raise ValueError(f"window {i} has length {len(s)}, expected {WINDOW}")
        hit = False
        for j, aa in enumerate(s):
            k = AA_TO_INT.get(aa)
            if k is None:
                k, unknown, hit = pad, unknown + 1, True
            out[i, j] = k
        rows += hit
    if unknown and report:
        print(f"  {report}: {unknown} non-standard residues in {rows} windows "
              f"({100*rows/max(len(seqs),1):.2f}%) mapped to pad")
    return out


def _load_csv(path: str, with_pssm: bool) -> dict:
    df = pd.read_csv(path)
    d = {
        "tok": _encode_seqs(df["sequence"].values),
        "plm": np.stack([_parse_vec(x) for x in df["embedding"].values]),
        "y": df["label"].values.astype(np.int64),
        # np.str_ (not object) so the cache loads with allow_pickle=False.
        # pandas 3 returns a StringArray whose .astype(str) is still object.
        "protein_id": np.asarray(df["protein_id"].tolist(), dtype=np.str_),
        "site": df["site"].values.astype(np.int64),
        "seq": np.asarray(df["sequence"].tolist(), dtype=np.str_),
    }
    if with_pssm and "PSSM" in df.columns:
        d["pssm"] = np.stack([_parse_vec(x) for x in df["PSSM"].values])
    return d


def build_cache(force: bool = False) -> str:
    """Parse the ResLysEmbed CSVs into one .npz. Returns the cache path."""
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, "prott5_target.npz")
    if os.path.exists(out) and not force:
        return out

    blobs = {}
    for split, fname in [
        ("train", "train_t5_pssm.csv"),
        ("val", "val_t5_pssm.csv"),
        ("test", "test_t5_pssm.csv"),
    ]:
        d = _load_csv(os.path.join(EMB, fname), with_pssm=True)
        print(f"{split:6s} n={len(d['y']):6d}  pos={int(d['y'].sum()):5d}  "
              f"neg={int((d['y'] == 0).sum()):5d}  plm={d['plm'].shape}")
        for k, v in d.items():
            blobs[f"{split}_{k}"] = v

    d = _load_csv(DBPTM, with_pssm=False)
    print(f"{'dbptm':6s} n={len(d['y']):6d}  pos={int(d['y'].sum()):5d}  "
          f"neg={int((d['y'] == 0).sum()):5d}  plm={d['plm'].shape}")
    for k, v in d.items():
        blobs[f"dbptm_{k}"] = v

    np.savez_compressed(out, **blobs)
    print(f"\ncached -> {out}  ({os.path.getsize(out) / 1e6:.0f} MB)")
    return out


class Data:
    """Thin accessor over the cache."""

    def __init__(self, path: str | None = None):
        path = path or os.path.join(CACHE, "prott5_target.npz")
        if not os.path.exists(path):
            build_cache()
        self.z = np.load(path, allow_pickle=False)

    def split(self, name: str) -> dict:
        pre = f"{name}_"
        return {k[len(pre):]: self.z[k] for k in self.z.files if k.startswith(pre)}

    def attach_window(self, kind: str = "prott5") -> None:
        """Attach per-residue window embeddings from extract_plm.py output.

        The extractor writes one flat table in the order
        train, val, test, dbptm, so rows are sliced back out by `split`.
        Stored fp16 to keep 16,782 x 33 x 1024 on disk at ~1.1 GB.
        """
        p = os.path.join(CACHE, "plm", f"{kind}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} not found -- run: python src/extract_plm.py --kind {kind}")
        z = np.load(p, allow_pickle=False)
        split = z["split"]
        # Read each array ONCE: z[...] decompresses on every access, and the
        # window array is ~1.1 GB, so the obvious comprehension would pull it
        # four times.
        win, tgt, done = z["window"], z["target"], z["done"]
        parts = {s: (split == s) for s in ("train", "val", "test", "dbptm")}
        self._win = {s: win[m] for s, m in parts.items()}
        self._win_target = {s: tgt[m] for s, m in parts.items()}
        self._win_done = {s: done[m] for s, m in parts.items()}
        del win, tgt, done
        for s, w in self._win.items():
            n = len(self.split(s)["y"])
            if len(w) != n:
                raise ValueError(f"{s}: window rows {len(w)} != sites {n}")

    def attach_extra(self, kind: str = "prott5_all") -> dict:
        """Load the negatives that random undersampling discarded.

        ResLysEmbed keeps 4,392 of 48,910 available training negatives and
        then tests on the natural 1:11.7 ratio. These are the other ~44.5k,
        embedded by the same pipeline. Returns the extra rows AND replaces
        the main splits' target vectors from the same file, so train and
        augmentation features come from one extraction.
        """
        p = os.path.join(CACHE, "plm", f"{kind}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} not found -- run: python src/extract_plm.py "
                f"--kind prott5 --extra-negatives --target-only --out {kind}")
        z = np.load(p, allow_pickle=False)
        sp, tgt = z["split"], z["target"]
        m = sp == "train_extra"
        self._extra = {
            "tok": _encode_seqs(z["sequence"][m], report="recovered negatives"),
            "plm": tgt[m].astype(np.float32),
            "y": z["label"][m].astype(np.int64),
            "protein_id": z["protein_id"][m],
        }
        self._extra_main = {s: tgt[sp == s].astype(np.float32)
                            for s in ("train", "val", "test", "dbptm")}
        return self._extra

    def attach_layers(self, kind: str = "prott5_layers") -> int:
        """Per-layer target vectors: (N, n_layers, d) per split."""
        p = os.path.join(CACHE, "plm", f"{kind}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} not found -- run: python src/extract_plm.py "
                f"--kind prott5 --layers --out {kind}")
        z = np.load(p, allow_pickle=False)
        sp, tgt = z["split"], z["target"]
        self._layers = {s: tgt[sp == s].astype(np.float32)
                        for s in ("train", "val", "test", "dbptm")}
        return tgt.shape[1]

    def layers(self, split: str) -> np.ndarray:
        return self._layers[split]

    def layers_pool(self) -> np.ndarray:
        return np.concatenate([self._layers["train"], self._layers["val"]])

    def extra(self) -> dict:
        return self._extra

    def extra_main_target(self, split: str) -> np.ndarray:
        """Main-split target vectors from the same file as the extras."""
        return self._extra_main[split]

    def window(self, split: str) -> np.ndarray:
        return self._win[split]

    def window_pool(self) -> np.ndarray:
        return np.concatenate([self._win["train"], self._win["val"]])

    def target_from_window(self, split: str) -> np.ndarray:
        return self._win_target[split]

    def cv_pool(self) -> dict:
        """train + val concatenated.

        This is exactly what ResLysEmbed cross-validates over
        (Training_Code.ipynb does `train = pd.concat([train, val])`
        then `kf.split(X)`), so matching it keeps the baseline faithful.
        """
        a, b = self.split("train"), self.split("val")
        keys = [k for k in a if k in b]
        return {k: np.concatenate([a[k], b[k]]) for k in keys}


if __name__ == "__main__":
    build_cache(force=True)
