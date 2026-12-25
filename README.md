# SUCCINCT

**SUCC**inylation prediction with **I**mbalance-aware **N**egative **C**overage
and **T**hreshold calibration.

An improvement over
[ResLysEmbed](https://doi.org/10.1093/bioadv/vbaf198) (Ghosh, Nafi & Rahman,
*Bioinformatics Advances*, 2025) that changes the training protocol and
leaves the network alone.

This repository is the reproducibility artefact for the manuscript, not a
copy of it: the LaTeX sources are kept out of version control while the paper
is under review. Everything needed to regenerate every number, table and
figure in the paper is here.

## The result, in one paragraph

We started out to beat ResLysEmbed with a better architecture. Sixteen
configurations across three model families later — including every mechanism
we could motivate from the reference study's own SHAP and feature-selection
analyses — **none beat the baseline significantly and two were much worse**.
What did work was leaving the 93,082-parameter network exactly as it is and
fixing two protocol choices the whole subfield shares:

1. **Train on the negatives that exist.** The benchmark's training proteins
   hold 48,910 negative lysine sites; undersampling keeps 4,392 and throws
   away 44,518 (91%). We recover all of them.
2. **Choose the threshold under the deployment prior.** Not 0.5, and not the
   value balanced-CV tuning gives you — that one moves the threshold *down*
   and costs 0.013 test MCC.

Independent test set, against our own faithful reproduction of the same model:

| | MCC | AUROC | AUPRC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| ResLysEmbed (reproduced) | 0.3621 | 0.8731 | 0.3335 | 0.2383 | **0.8221** | 0.3694 |
| **SUCCINCT** | **0.4095** | **0.8893** | **0.3922** | **0.3223** | 0.6957 | **0.4406** |
| Δ (paired bootstrap, 5,000) | +0.047 | +0.016 | +0.059 | +0.084 | −0.127 | +0.071 |
| *p* | 0.011 | 0.004 | <0.001 | <0.001 | <0.001 | <0.001 |

Both **threshold-free** metrics improve, which is what separates a real
ranking improvement from a change of operating point. The gain costs recall;
`src/operating.py` reports precision at matched recall so the trade is
explicit.

## Reproduction fidelity

The comparison is only worth something if the baseline works. Our PyTorch
port reproduces the published parameter count **exactly** (93,082) and the
published independent-test AUROC to four decimals (0.8731 vs 0.8733). Our
10-fold CV MCC (0.5850) falls between the two values the reference
publication reports for the same model (0.5941 and 0.5733).

## Three traps that shape how results here are produced

- A naive PyTorch port under-trains by **~0.08 MCC** because `nn.Embedding`
  defaults to `N(0, 1)` while Keras uses `U(-0.05, 0.05)` — twenty times
  larger. See `models.keras_init_`. Without it the baseline is handicapped
  and any comparison against it is worthless.
- cuDNN's default algorithm choice is non-deterministic and swings a single
  fold by **±0.045 MCC**, enough to invert a ranking. Everything sets
  `cudnn.deterministic`; nothing is concluded from fewer than ten folds.
- `Training_Code.ipynb` does `train = pd.concat([train, val])` and then
  passes the same `val` as `validation_data`, so its printed "validation"
  accuracies are training numbers. **Nothing here early-stops on an
  evaluation fold**; all arms use fixed epoch budgets.

A fourth, which affects reading the published tables rather than our code:
the CV table's "AUROC" column is `(recall + specificity) / 2`, i.e. balanced
accuracy. `metrics.balanced_acc` reproduces it; `metrics.compute` reports
true AUROC from probabilities.

## Layout

```
src/data.py         ResLysEmbed CSVs -> cached .npz
src/models.py       faithful ResLysEmbed port, comparator architectures,
                    and the abandoned CAFELys family (kept so old results load)
src/metrics.py      the 8 reported metrics + prior-weighted MCC
src/train.py        matched-fold CV runner + held-out evaluation
src/extract_plm.py  per-residue extraction (ProtT5 / ESM-C / Ankh3)
src/significance.py paired bootstrap
src/operating.py    precision at matched recall
src/figures.py      manuscript figures  -> figures/
src/tables.py       manuscript tables   -> paper/tables/ (created on demand)
data/               caches -- NOT in this repository, see "Getting the data"
results/            one JSON per run, with held-out probability vectors
figures/            the nine manuscript figures, as committed PDFs
```

## Getting the data

**`data/` is not in this repository.** It holds roughly 2.1 GB of cached
per-residue ProtT5 embeddings, far past what GitHub accepts, so it is
gitignored and rebuilt locally. Nothing is lost: it is a cache, derived
entirely from the files ResLysEmbed releases.

Two steps, in order.

**1. Get the ResLysEmbed release.** All inputs are the files distributed with
[ResLysEmbed](https://doi.org/10.1093/bioadv/vbaf198) (Ghosh, Nafi & Rahman,
*Bioinformatics Advances*, 2025), unmodified: the training and validation
CSVs, the 253/2,973 independent test set, and the dbPTM1815 external set.
Unpack it anywhere and point this code at it:

```powershell
$env:SUCCINCT_RESLYSEMBED = "C:\path\to\ResLysEmbed"
```

`src/data.py` expects that checkout's own layout --
`Embeddings/Prot_t5/{train,val,test}_t5_pssm.csv` and
`Revision/DbPtm/Test/dbptm_benchmark_filtered.csv`. Without the variable it
falls back to the path this work was done at, which will not exist on your
machine.

**2. Build the cache.**

```powershell
.venv\Scripts\python.exe src\data.py                 # CSVs -> data/*.npz
.venv\Scripts\python.exe src\extract_plm.py --kind prott5
.venv\Scripts\python.exe src\extract_plm.py --kind prott5 --extra-negatives `
                                            --target-only --out prott5_all
```

The second and third commands run ProtT5-XL-UniRef50 over every training
protein and are the expensive part -- about an hour on an 8 GB GPU, and the
only step that needs one. They write `data/prott5_target.npz` and
`data/plm/`. Note that the embeddings are extracted fresh from the full
protein sequences rather than taken from ResLysEmbed's distributed vectors;
that is deliberate, and Section 3.7 of the paper explains why.

Skipping either step leaves `src/train.py` with a missing-file error.

## Running

With `data/` built, as above:

```powershell
powershell -File forward.ps1   # architecture, one mechanism at a time
powershell -File final.ps1     # reproduction + the two levers
powershell -File cross.ps1     # protocol x architecture (6 runs)

.venv\Scripts\python.exe src\significance.py
.venv\Scripts\python.exe src\operating.py
.venv\Scripts\python.exe src\figures.py
.venv\Scripts\python.exe src\tables.py
```

Roughly eight GPU-hours end to end on one RTX 4070 Laptop (8 GB), the cache
build included.

`src/figures.py` writes to `figures/`; `src/tables.py` writes to
`paper/tables/`, which it creates. The manuscript that consumes those tables
is not in this repository (see the note at the top).

## A note on the PLM features

The embeddings are extracted here from the full protein sequences rather than
taken from ResLysEmbed's distributed vectors. The two agree at cosine 0.991
on train/val/test but at only **0.26** on dbPTM1815, which is one of the six
reproducibility defects documented in the paper. Extracting them afresh is
also the only way to obtain features for the 44,518 recovered negatives,
which have no distributed vectors.

## Naming

The project began as **CAFE-Lys** (*Cross-Attentive Fusion of Embeddings*).
Cross-attention, FiLM conditioning and window-level PLM fusion were built,
measured and removed because they did not help. Naming a method after
mechanisms it does not contain would misrepresent it, hence SUCCINCT. The
`CAFELys` classes in `src/models.py` keep their original names so the stored
result JSONs still resolve; they are the *abandoned* architecture, not the
method.
