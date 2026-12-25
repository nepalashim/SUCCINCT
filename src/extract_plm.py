"""Per-residue PLM embedding extraction for every lysine site.

Saves BOTH representations per site:
  target : (N, d)      the target lysine's vector  -- what ResLysEmbed used
  window : (N, 33, d)  the whole 33-residue window -- for the window-level arms

Embeddings always come from the FULL protein forward pass, then the window is
sliced out, so every residue keeps its real long-range context.

Alignment is the thing that silently breaks this kind of pipeline: each model
puts a different number of special tokens before residue 0. `_residue_offset`
derives the offset from the tokenizer instead of hard-coding it, and
`--check` asserts the recovered residue letters equal the stored window.
"""

from __future__ import annotations

import argparse, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import RES, EMB, DBPTM, WINDOW, TARGET_IDX   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "plm")
AA = set("ACDEFGHIKLMNPQRSTVWY")

MODELS = {
    "prott5":  "Rostlab/prot_t5_xl_uniref50",
    "ankh3":   "ElnaggarLab/ankh3-large",
    "esmc":    "EvolutionaryScale/esmc-600m-2024-12",
}

FASTAS = [
    os.path.join(RES, "Dataset", "full_sequences", "train_sequence.fasta"),
    os.path.join(RES, "Dataset", "full_sequences", "test_sequence.fasta"),
    os.path.join(RES, "Revision", "DbPtm", "DbPtm_full_sequences.fasta"),
]


# --------------------------------------------------------------------------
def read_fastas() -> dict[str, str]:
    """protein_id -> full sequence.

    Registers BOTH UniProt keys for every record, because the two site
    tables disagree on which one they use: the train/test CSVs key on the
    accession (`P93206`) while the dbPTM1815 CSV keys on the entry name
    (`40C1_ORYSJ`). Header form: `>sp|P93206|14331_SOLLC 14-3-3 protein...`
    """
    seqs: dict[str, str] = {}

    def commit(keys, buf):
        s = "".join(buf)
        for k in keys:
            if k:
                seqs.setdefault(k, s)

    for path in FASTAS:
        if not os.path.exists(path):
            print(f"  ! missing {path}")
            continue
        keys, buf = (), []
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(">"):
                    if keys:
                        commit(keys, buf)
                    parts = line[1:].split("|")
                    if len(parts) > 2:
                        keys = (parts[1].strip(), parts[2].split()[0].strip())
                    elif len(parts) == 2:
                        keys = (parts[1].strip(),)
                    else:
                        keys = (parts[0].split()[0],)
                    buf = []
                else:
                    buf.append(line)
        if keys:
            commit(keys, buf)
    return seqs


def site_table(extra_negatives: bool = False) -> pd.DataFrame:
    """Every (split, protein_id, site, window) we need an embedding for."""
    frames = []
    for split, path in [
        ("train", os.path.join(EMB, "train_t5_pssm.csv")),
        ("val",   os.path.join(EMB, "val_t5_pssm.csv")),
        ("test",  os.path.join(EMB, "test_t5_pssm.csv")),
        ("dbptm", DBPTM),
    ]:
        df = pd.read_csv(path, usecols=["protein_id", "site", "sequence", "label"])
        df["split"] = split
        frames.append(df)
    tab = pd.concat(frames, ignore_index=True)

    if extra_negatives:
        tab = pd.concat([tab, _extra_negatives(tab)], ignore_index=True)
    return tab


def _extra_negatives(tab: pd.DataFrame) -> pd.DataFrame:
    """Recover the negatives that random undersampling discarded.

    ResLysEmbed balances training by keeping only 4,392 of 48,910 available
    negatives (91% discarded) while the test set keeps the natural 1:11.7
    ratio. Every lysine in a training protein that is not an annotated
    positive is a valid negative, so they are fully recoverable.

    Only proteins already present in the train/val splits are used, so this
    introduces no protein the original training set did not already contain.
    """
    seqs = read_fastas()
    tr = tab[tab["split"].isin(["train", "val"])]
    known = {(p, s) for p, s in zip(tr["protein_id"], tr["site"])}
    # positives anywhere in the benchmark must never become negatives
    pos_any = {(p, s) for p, s, l in
               zip(tab["protein_id"], tab["site"], tab["label"]) if l == 1}

    rows = []
    for pid in sorted(set(tr["protein_id"])):
        s = seqs.get(pid)
        if s is None:
            continue
        for i, ch in enumerate(s):
            if ch != "K":
                continue
            site = i + 1
            if (pid, site) in known or (pid, site) in pos_any:
                continue
            win = "".join(s[j] if 0 <= j < len(s) else "-"
                          for j in range(i - TARGET_IDX, i + TARGET_IDX + 1))
            rows.append((pid, site, win, 0, "train_extra"))
    out = pd.DataFrame(rows, columns=["protein_id", "site", "sequence",
                                      "label", "split"])
    print(f"  recovered {len(out)} discarded negatives "
          f"from {out['protein_id'].nunique()} training proteins")
    return out


# --------------------------------------------------------------------------
def _residue_offset(tok, seq_str: str, first_res: str) -> int:
    """How many leading tokens precede residue 0, derived not assumed."""
    ids = tok(seq_str, return_tensors=None)["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    for i, t in enumerate(toks):
        s = t.replace("\u2581", "").strip()
        if len(s) == 1 and s.upper() == first_res.upper():
            return i
    raise RuntimeError(f"cannot locate residue 0 in {toks[:8]}")


class Encoder:
    """Uniform interface over the three model families."""

    def __init__(self, kind: str, device, dtype=torch.float16):
        self.kind, self.device, self.dtype = kind, device, dtype
        name = MODELS[kind]
        if kind == "esmc":
            from esm.models.esmc import ESMC
            self.model = ESMC.from_pretrained("esmc_600m").to(device).eval()
            self.dim = 1152
            self.tok = None
        else:
            from transformers import AutoTokenizer, T5EncoderModel
            self.tok = AutoTokenizer.from_pretrained(name, do_lower_case=False)
            self.model = (T5EncoderModel.from_pretrained(name, torch_dtype=dtype)
                          .to(device).eval())
            self.dim = self.model.config.d_model
        # Ankh3 is multi-task; '[NLU]' is the understanding prefix. The model
        # card notes '[S2S]' can give better embeddings -- worth testing.
        self.prefix = os.environ.get("ANKH3_PREFIX", "[NLU]") if kind == "ankh3" else ""

    def _prep(self, seq: str) -> str:
        """Per-family input formatting. Verified against each tokenizer:

          ProtT5 : MUST be space-separated  -> ['_M','_K',...,'</s>']
          Ankh3  : MUST NOT be spaced       -> spacing yields one <unk>
                   per residue (silently destroying the embedding), so
                   residues are passed contiguously after the task prefix.
        """
        import re
        s = re.sub(r"[UZOB]", "X", seq)
        if self.kind == "prott5":
            return " ".join(s)
        if self.kind == "ankh3":
            return self.prefix + s
        return s

    @torch.no_grad()
    def encode(self, seq: str, chunk: int = 800, overlap: int = 128,
               layers: bool = False) -> np.ndarray:
        """-> (L, d) per-residue embeddings, aligned to seq[0..L-1].

        Long proteins are encoded in OVERLAPPING chunks rather than skipped.
        T5's relative position bias is O(L^2 * heads): at L=3000 that is a
        1.15 GB contiguous allocation, which does not fit beside the model on
        8 GB. With chunk=800 it is ~128 MB. Only the central region of each
        chunk is kept, so every retained residue still has >=`overlap`
        residues of real context on the trimmed side -- far more than the
        +-16 the window needs.
        """
        one = self._encode_layers if layers else self._encode_one
        L = len(seq)
        if L <= chunk:
            return one(seq)

        probe = one(seq[:1])
        # residue axis is last-but-one for layer stacks, first otherwise
        out = (np.zeros((probe.shape[0], L, self.dim), dtype=np.float32)
               if layers else np.zeros((L, self.dim), dtype=np.float32))
        stride = chunk - 2 * overlap
        start = 0
        while start < L:
            end = min(start + chunk, L)
            E = one(seq[start:end])
            lo = start if start == 0 else start + overlap
            hi = end if end == L else end - overlap
            if layers:
                out[:, lo:hi] = E[:, lo - start:hi - start]
            else:
                out[lo:hi] = E[lo - start:hi - start]
            if end == L:
                break
            start += stride
        return out

    @torch.no_grad()
    def _encode_layers(self, seq: str) -> np.ndarray:
        """-> (n_layers+1, L, d): every encoder layer, not just the last.

        ResLysEmbed uses the final layer only. For per-residue tasks the last
        layer is specialised toward the pretraining objective, and middle
        layers usually carry cleaner residue-level information, so exposing
        all of them lets a 24-parameter scalar mix pick the depth.
        """
        text = self._prep(seq)
        off = _residue_offset(self.tok, text, seq[0])
        enc = self.tok(text, return_tensors="pt").to(self.device)
        out = self.model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, 0)[:, 0]        # (n+1, T, d)
        return hs[:, off:off + len(seq)].float().cpu().numpy()

    @torch.no_grad()
    def _encode_one(self, seq: str) -> np.ndarray:
        if self.kind == "esmc":
            from esm.sdk.api import ESMProtein, LogitsConfig
            p = self.model.encode(ESMProtein(sequence=seq))
            out = self.model.logits(
                p, LogitsConfig(sequence=True, return_embeddings=True)
            )
            emb = out.embeddings[0]              # (1+L+1, d)
            return emb[1:1 + len(seq)].float().cpu().numpy()

        text = self._prep(seq)
        off = _residue_offset(self.tok, text, seq[0])
        enc = self.tok(text, return_tensors="pt").to(self.device)
        emb = self.model(**enc).last_hidden_state[0]
        return emb[off:off + len(seq)].float().cpu().numpy()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(MODELS))
    ap.add_argument("--max-len", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=800,
                    help="residues per forward pass for long proteins")
    ap.add_argument("--extra-negatives", action="store_true",
                    help="also embed the ~46k negatives undersampling discarded")
    ap.add_argument("--out", default=None, help="output basename override")
    ap.add_argument("--layers", action="store_true",
                    help="save the target residue at EVERY encoder layer "
                         "(n, n_layers+1, d) for a learned scalar mix")
    ap.add_argument("--target-only", action="store_true",
                    help="skip the 33xd window array (62.8k sites x 33 x 1024 "
                         "fp16 is 4.2 GB; target-only is 129 MB)")
    ap.add_argument("--check", action="store_true", default=True)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seqs = read_fastas()
    tab = site_table(extra_negatives=a.extra_negatives)
    print(f"proteins with sequence: {len(seqs)}   sites: {len(tab)}")

    missing = sorted(set(tab["protein_id"]) - set(seqs))
    if missing:
        print(f"  ! {len(missing)} proteins without a sequence, e.g. {missing[:5]}")

    # The load-bearing assertion: the stored 33-mer must be reconstructible
    # from the full sequence at `site - 1`. This catches off-by-one indexing
    # and wrong-sequence lookups, which are the two ways this pipeline fails
    # silently. (A non-K centre is NOT an error here: 18 sites in the
    # ResLysEmbed test set -- all in P0CE49 -- are annotated on non-lysine
    # residues upstream, while their windows reconstruct exactly.)
    bad_win, non_k = 0, 0
    for r in tab.itertuples():
        s = seqs.get(r.protein_id)
        if s is None:
            continue
        i = r.site - 1
        if not (0 <= i < len(s)):
            bad_win += 1
            continue
        rec = "".join(s[j] if 0 <= j < len(s) else "-"
                      for j in range(i - TARGET_IDX, i + TARGET_IDX + 1))
        if rec != r.sequence:
            bad_win += 1
        if s[i] != "K":
            non_k += 1
    print(f"  window reconstruction: {bad_win} mismatches; "
          f"non-lysine centres: {non_k}")
    if bad_win:
        raise SystemExit(
            f"{bad_win} windows do not reconstruct -- indexing is wrong, "
            "fix before extracting (embeddings would be silently misaligned)")

    enc = Encoder(a.kind, dev)
    print(f"model={a.kind} dim={enc.dim} device={dev}")

    order = sorted(set(tab["protein_id"]) & set(seqs), key=lambda p: len(seqs[p]))
    by_prot = {p: g for p, g in tab.groupby("protein_id")}

    n = len(tab)
    if a.layers:
        n_layers = enc.encode("MKV", layers=True).shape[0]
        print(f"  layer mode: {n_layers} hidden states "
              f"-> {n * n_layers * enc.dim * 2 / 1e9:.2f} GB")
        W, T = None, np.zeros((n, n_layers, enc.dim), dtype=np.float16)
    else:
        W = (None if a.target_only
             else np.zeros((n, WINDOW, enc.dim), dtype=np.float16))
        T = np.zeros((n, enc.dim), dtype=np.float16)
    done = np.zeros(n, dtype=bool)

    for k, pid in enumerate(order):
        s = seqs[pid][: a.max_len]
        E, chunk = None, a.chunk
        while E is None and chunk >= 128:
            try:
                E = enc.encode(s, chunk=chunk, overlap=min(128, chunk // 4),
                               layers=a.layers)
            except Exception as e:                 # torch 2.14 raises
                if "out of memory" not in str(e).lower():   # AcceleratorError,
                    raise                                   # not OOMError
                torch.cuda.empty_cache()
                chunk //= 2
                print(f"  ! OOM on {pid} (len {len(s)}), retry chunk={chunk}",
                      flush=True)
        if E is None:
            print(f"  ! giving up on {pid} (len {len(s)})")
            continue

        pad = np.zeros(enc.dim, dtype=np.float32)
        n_res = E.shape[1] if a.layers else len(E)
        for r in by_prot[pid].itertuples():
            i = r.site - 1
            if i >= n_res:
                continue
            if a.layers:
                T[r.Index] = E[:, i].astype(np.float16)
                done[r.Index] = True
                continue
            if W is not None:
                win = np.stack([
                    E[j] if 0 <= j < len(E) else pad
                    for j in range(i - TARGET_IDX, i + TARGET_IDX + 1)
                ])
                W[r.Index] = win.astype(np.float16)
            T[r.Index] = E[i].astype(np.float16)
            done[r.Index] = True

        if (k + 1) % 200 == 0:
            print(f"  {k+1}/{len(order)} proteins  "
                  f"({done.sum()}/{n} sites)", flush=True)

    path = os.path.join(OUT, f"{a.out or a.kind}.npz")
    # np.str_, not object: pandas 3 returns StringArray whose .astype(str)
    # stays object, and those cannot be read back with allow_pickle=False.
    arrays = {} if W is None else {"window": W}
    np.savez(
        path, **arrays, target=T, done=done,
        split=np.asarray(tab["split"].tolist(), dtype=np.str_),
        label=tab["label"].values.astype(np.int64),
        protein_id=np.asarray(tab["protein_id"].tolist(), dtype=np.str_),
        site=tab["site"].values.astype(np.int64),
        sequence=np.asarray(tab["sequence"].tolist(), dtype=np.str_),
        dim=np.array([enc.dim]),
    )
    print(f"\n{done.sum()}/{n} sites embedded -> {path} "
          f"({os.path.getsize(path)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
