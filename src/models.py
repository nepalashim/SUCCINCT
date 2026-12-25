"""Models: a faithful ResLysEmbed port, the comparator architectures, and
the CAFE-Lys architecture family.

Naming: CAFELys/CAFELys2 are the cross-attentive architecture family that was
built, measured and ABANDONED (it never beat the baseline). The method the
paper proposes is SUCCINCT, which is a training protocol, not an
architecture -- it runs on the unmodified ResLysEmbed port above. The class
names are kept so that the stored result JSONs still resolve.

The port exists so the comparison is against a baseline that actually
reproduces, not against a handicapped one. Keras and PyTorch disagree on
default initialisation and that alone is worth ~0.08 MCC here, so
`keras_init_` is load-bearing — see the note on it.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 21
WINDOW = 33
TARGET_IDX = 16


# --------------------------------------------------------------------------
# initialisation
# --------------------------------------------------------------------------
def keras_init_(module: nn.Module) -> None:
    """Match tf.keras defaults.

    Keras                               PyTorch default
    -----                               ---------------
    Embedding : U(-0.05, 0.05)          N(0, 1)            <- 20x too large
    Dense/Conv: glorot_uniform, bias 0  kaiming_uniform, bias U(...)

    At lr=1e-4 for 40 fixed epochs the oversized embedding never recovers,
    so a naive port silently under-trains and looks like a modelling result.
    """
    for m in module.modules():
        if isinstance(m, nn.Embedding):
            nn.init.uniform_(m.weight, -0.05, 0.05)
        elif isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------
# baseline: ResLysEmbed
# --------------------------------------------------------------------------
class _ResBlockConcat(nn.Module):
    """ResLysEmbed's 'residual' block.

    Note the skip is Concatenate, not Add -- DenseNet-style, despite the
    ResNet framing in the paper. Reproduced as-is on purpose.
    """

    def __init__(self, c_in: int, filters: int):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, filters, 3, padding=1)
        self.c2 = nn.Conv1d(filters, filters, 3, padding=1)
        self.c_out = filters + c_in

    def forward(self, x):                      # x: (B, C, L)
        h = F.relu(self.c1(x))
        h = F.relu(self.c2(h))
        return torch.cat([h, x], dim=1)


class ResLysEmbed(nn.Module):
    """Port of build_resnet_model() from Codes/Training_Code.ipynb."""

    def __init__(self, plm_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 21)
        self.b1 = _ResBlockConcat(21, 32)       # -> 53 ch
        self.b2 = _ResBlockConcat(self.b1.c_out, 64)   # -> 117 ch
        self.pool = nn.MaxPool1d(2)
        # 33 -> 16 -> 8
        self.fc_seq = nn.Linear(self.b2.c_out * 8, 32)
        self.fc_plm = nn.Linear(plm_dim, 32)
        self.head = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.do = nn.Dropout(dropout)
        keras_init_(self)

    def forward(self, tok, plm):
        x = self.emb(tok).transpose(1, 2)       # (B, 21, 33)
        x = self.pool(self.b1(x))               # (B, 53, 16)
        x = self.pool(self.b2(x))               # (B, 117, 8)
        x = x.flatten(1)
        x = self.do(F.relu(self.fc_seq(x)))
        p = self.do(F.relu(self.fc_plm(plm)))
        h = torch.cat([x, p], dim=1)
        h = self.do(F.relu(self.head(h)))
        return self.out(h).squeeze(-1)          # logits


class ScalarMix(nn.Module):
    """Learned softmax-weighted mix over a PLM's hidden layers (ELMo-style).

    ResLysEmbed feeds the FINAL ProtT5 layer only. For per-residue tasks the
    last layer is specialised toward the pretraining objective, while middle
    layers usually carry cleaner residue-level information. This lets the
    model choose its own depth for 25 extra parameters (24 weights + gamma),
    which is the cheapest possible way to change the input representation --
    and the representation is where every architectural attempt so far
    failed to find headroom.
    """

    def __init__(self, n_layers: int, learn_gamma: bool = True,
                 rms_norm: bool = True, gamma_init: float = 0.19):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))      # uniform at init
        self.rms_norm = rms_norm
        # gamma_init ~ the FINAL layer's typical RMS, so a normalised mix
        # arrives at fc_plm on the same scale the baseline was built for and
        # only the layer CHOICE differs between arms, not the input scale.
        self.gamma = (nn.Parameter(torch.full((1,), gamma_init))
                      if learn_gamma else None)

    def forward(self, x):                 # x: (B, n_layers, d)
        if self.rms_norm:
            # T5 layer-norms only its output, so hidden states grow ~350x
            # with depth (norm 52 at layer 0 -> 2137 at layer 20 -> 6 at the
            # final layer). Without this the softmax mix is decided by scale,
            # not by usefulness.
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        a = self.w.softmax(0).view(1, -1, 1)
        out = (x * a).sum(1)
        return out * self.gamma if self.gamma is not None else out

    def weights(self):
        return self.w.detach().softmax(0).cpu().numpy()


# --------------------------------------------------------------------------
# ResLysEmbed + one mechanism at a time
# --------------------------------------------------------------------------
class ResLysEmbedPlus(nn.Module):
    """The faithful baseline, with each candidate mechanism as an OFF switch.

    Why this exists: the v2 architecture sits 0.15 MCC below the baseline even at
    matched parameter count and matched training recipe, so the deficit is
    structural, not capacity or optimisation. Rather than debug a model that
    is already losing, this starts from the known-good 0.604 baseline and
    adds mechanisms one at a time -- forward selection against a strong
    reference instead of backward repair of a weak one.

    With every switch False this is numerically identical to `ResLysEmbed`.
    """

    def __init__(
        self,
        plm_dim: int = 1024,
        dropout: float = 0.3,
        win_dim: int | None = None,
        use_pos: bool = False,
        use_film: bool = False,
        use_addskip: bool = False,
        use_attn: bool = False,
        use_dist: bool = False,
        use_bilinear: bool = False,
        use_window: bool = False,
        d_attn: int = 32,
        n_heads: int = 4,
        bil_rank: int = 8,
        n_layers: int = 0,          # >0 enables the scalar mix
    ):
        super().__init__()
        self.mix = ScalarMix(n_layers) if n_layers else None
        self.use_pos, self.use_film = use_pos, use_film
        self.use_attn, self.use_bilinear = use_attn, use_bilinear
        self.use_window, self.use_addskip = use_window, use_addskip
        E = 21                                   # baseline embedding width

        self.emb = nn.Embedding(VOCAB, E)
        if use_pos:
            self.pos_emb = nn.Embedding(WINDOW, E)
        if use_window:
            self.win_proj = nn.Linear(win_dim or plm_dim, E)
        if use_film:
            self.film = FiLM(32, E)

        if use_addskip:
            self.a1 = nn.Conv1d(E, 32, 3, padding=1)
            self.a2 = nn.Conv1d(32, 32, 3, padding=1)
            self.a_in = nn.Conv1d(E, 32, 1)
            self.b1 = nn.Conv1d(32, 64, 3, padding=1)
            self.b2 = nn.Conv1d(64, 64, 3, padding=1)
            self.b_in = nn.Conv1d(32, 64, 1)
            seq_ch = 64
        else:
            self.blk1 = _ResBlockConcat(E, 32)
            self.blk2 = _ResBlockConcat(self.blk1.c_out, 64)
            seq_ch = self.blk2.c_out
        self.pool = nn.MaxPool1d(2)

        self.fc_seq = nn.Linear(seq_ch * 8, 32)
        self.fc_plm = nn.Linear(plm_dim, 32)

        extra = 0
        if use_attn:
            self.q = nn.Linear(32, d_attn)
            self.k = nn.Linear(E, d_attn)
            self.v = nn.Linear(E, d_attn)
            self.n_heads = n_heads if d_attn % n_heads == 0 else 1
            self.dist = MonotonicDistanceBias(self.n_heads) if use_dist else None
            extra += d_attn
        if use_bilinear:
            self.bu = nn.Linear(E, bil_rank, bias=False)
            self.bv = nn.Linear(E, bil_rank, bias=False)
            extra += bil_rank

        self.head = nn.Linear(64 + extra, 32)
        self.out = nn.Linear(32, 1)
        self.do = nn.Dropout(dropout)
        keras_init_(self)
        if use_film:
            nn.init.zeros_(self.film.to_gb.weight)
            nn.init.zeros_(self.film.to_gb.bias)

    def forward(self, tok, plm, plm_window=None, return_attn: bool = False):
        B = tok.size(0)
        x = self.emb(tok)                                   # (B, L, 21)
        if self.use_pos:
            pos = torch.arange(WINDOW, device=tok.device)
            x = x + self.pos_emb(pos).unsqueeze(0)
        if self.use_window and plm_window is not None:
            x = x + self.win_proj(plm_window)
        res_tokens = x                                      # for attn/bilinear

        if self.mix is not None:
            plm = self.mix(plm)                             # (B, n_layers, d)
        p = self.do(F.relu(self.fc_plm(plm)))               # (B, 32)

        h = x.transpose(1, 2)                               # (B, 21, L)
        if self.use_film:
            h = self.film(h, p)

        if self.use_addskip:
            z = F.relu(self.a2(F.relu(self.a1(h))) + self.a_in(h))
            z = self.pool(z)
            z = F.relu(self.b2(F.relu(self.b1(z))) + self.b_in(z))
            h = self.pool(z)
        else:
            h = self.pool(self.blk1(h))
            h = self.pool(self.blk2(h))

        s = self.do(F.relu(self.fc_seq(h.flatten(1))))      # (B, 32)
        parts = [s, p]
        w = None

        if self.use_attn:
            Q = self.q(p).view(B, self.n_heads, 1, -1)
            K = self.k(res_tokens).view(B, WINDOW, self.n_heads, -1).transpose(1, 2)
            V = self.v(res_tokens).view(B, WINDOW, self.n_heads, -1).transpose(1, 2)
            logits = (Q @ K.transpose(-2, -1)) / math.sqrt(K.size(-1))
            if self.dist is not None:
                logits = logits + self.dist(tok.device)[None, :, None, :]
            w = logits.softmax(-1)
            parts.append((w @ V).reshape(B, -1))
            w = w[:, :, 0, :].mean(1)

        if self.use_bilinear:
            tgt = res_tokens[:, TARGET_IDX, :]
            parts.append((self.bu(tgt).unsqueeze(1) * self.bv(res_tokens)).mean(1))

        z = self.do(F.relu(self.head(torch.cat(parts, dim=1))))
        logits = self.out(z).squeeze(-1)
        return (logits, w) if return_attn else logits


# --------------------------------------------------------------------------
# CAFE-Lys
# --------------------------------------------------------------------------
class FiLM(nn.Module):
    """Per-channel scale/shift generated from the PLM vector.

    Lets global protein context steer *what the conv stack looks for*,
    instead of the PLM only joining at the end by concatenation.
    """

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.to_gb = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)         # starts as identity

    def forward(self, x, cond):                 # x: (B, C, L)
        g, b = self.to_gb(cond).chunk(2, dim=-1)
        return x * (1 + g).unsqueeze(-1) + b.unsqueeze(-1)


class DilatedGLUBlock(nn.Module):
    """True additive residual + GLU gating, no pooling.

    Dilation widens the receptive field while the length stays 33, so the
    target lysine keeps a known index all the way to the classifier.
    ResLysEmbed's two MaxPool(2) collapse 33->8 and destroy that.
    """

    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.conv = nn.Conv1d(ch, 2 * ch, 3, padding=dilation, dilation=dilation)
        self.proj = nn.Conv1d(ch, ch, 1)
        self.do = nn.Dropout(dropout)

    def forward(self, x):                       # (B, C, L)
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        a, b = self.conv(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)                # GLU
        h = self.do(self.proj(h))
        return x + h                            # additive


class CAFELys(nn.Module):
    """Cross-Attentive Fusion of Embeddings for lysine succinylation.

    Four changes over ResLysEmbed, each aimed at a specific defect:

      1. relative-position embedding keyed on offset from the target K
         -- the model is told where the target is; ResLysEmbed is not,
         yet its own SHAP analysis shows contribution decays with distance.
      2. dilated residual stack, no pooling  -- positional resolution kept.
      3. FiLM conditioning -- PLM steers feature extraction, not just the head.
      4. target-anchored cross-attention -- replaces Flatten()+Dense with a
         permutation-aware pool whose weights are an exact per-position
         attribution (free interpretability; no KernelExplainer needed).

    `plm_window` optionally accepts per-residue PLM embeddings for the whole
    33-residue window instead of the target residue alone.
    """

    def __init__(
        self,
        plm_dim: int = 1024,
        d_model: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4),
        n_heads: int = 4,
        dropout: float = 0.3,
        use_window: bool = False,
        n_queries: int = 1,
        readout: str = "attn",       # 'attn' | 'hybrid'
        flat_ch: int = 8,
    ):
        super().__init__()
        self.use_window = use_window
        self.d_model = d_model
        self.readout = readout
        self.n_queries = n_queries

        self.tok_emb = nn.Embedding(VOCAB, d_model)
        self.pos_emb = nn.Embedding(WINDOW, d_model)   # indexed by offset+16

        self.plm_proj = nn.Sequential(
            nn.LayerNorm(plm_dim),
            nn.Linear(plm_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if use_window:
            self.plm_res_proj = nn.Linear(plm_dim, d_model)

        self.film = FiLM(d_model, d_model)
        self.blocks = nn.ModuleList(
            [DilatedGLUBlock(d_model, d, dropout) for d in dilations]
        )
        self.norm = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        # extra learned queries beyond the PLM-anchored one, so the pool is
        # not a single 64-d average of all 33 positions
        self.extra_q = (nn.Parameter(torch.randn(n_queries - 1, d_model) * 0.02)
                        if n_queries > 1 else None)

        feat = (2 + n_queries) * d_model        # ctx(es) + target + cond
        if readout == "hybrid":
            # position-aware low-rank readout: keeps *where* without the
            # baseline's 936-feature Flatten
            self.flat_proj = nn.Conv1d(d_model, flat_ch, 1)
            feat += WINDOW * flat_ch
        self.head = nn.Sequential(
            nn.Linear(feat, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        keras_init_(self)
        nn.init.zeros_(self.film.to_gb.weight)
        nn.init.zeros_(self.film.to_gb.bias)

    def forward(self, tok, plm, plm_window=None, return_attn: bool = False):
        B = tok.size(0)
        pos = torch.arange(WINDOW, device=tok.device).unsqueeze(0).expand(B, -1)
        x = self.tok_emb(tok) + self.pos_emb(pos)          # (B, L, D)

        if self.use_window and plm_window is not None:
            x = x + self.plm_res_proj(plm_window)

        cond = self.plm_proj(plm)                          # (B, D)

        x = x.transpose(1, 2)                              # (B, D, L)
        x = self.film(x, cond)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x.transpose(1, 2))                   # (B, L, D)

        q = cond.unsqueeze(1)                              # (B, 1, D)
        if self.extra_q is not None:
            q = torch.cat([q, self.extra_q.unsqueeze(0).expand(B, -1, -1)], dim=1)
        ctx, w = self.attn(q, x, x, need_weights=True, average_attn_weights=True)
        tgt = x[:, TARGET_IDX, :]                          # (B, D)

        parts = [ctx.reshape(B, -1), tgt, cond]
        if self.readout == "hybrid":
            parts.append(self.flat_proj(x.transpose(1, 2)).flatten(1))

        logits = self.head(torch.cat(parts, dim=1)).squeeze(-1)
        if return_attn:
            # w: (B, n_queries, L); query 0 is the PLM-anchored attribution
            return logits, w[:, 0, :]
        return logits


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# CAFE-Lys v2
# --------------------------------------------------------------------------
# Distance bins mirroring the SHAP binning in the ResLysEmbed revision, so
# the readout pools over the same structure their interpretability analysis
# found signal in. (|offset| from the target lysine.)
DIST_BINS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 16)]


class MonotonicDistanceBias(nn.Module):
    """A learned attention bias b(d), guaranteed non-increasing in |d|.

    ResLysEmbed *discovered* post hoc that SHAP contribution decays with
    sequence distance from the target, and that residues within 0-4 A of it
    dominate. This encodes that as an architectural prior instead: each head
    gets its own decay profile, parameterised as a negative cumulative sum of
    softplus steps, so monotonicity holds by construction rather than by
    regularisation. A head that wants a flat profile can drive the steps to 0.
    """

    def __init__(self, n_heads: int, max_d: int = 16):
        super().__init__()
        self.n_heads, self.max_d = n_heads, max_d
        self.steps = nn.Parameter(torch.full((n_heads, max_d), -2.0))

    def forward(self, device) -> torch.Tensor:
        s = F.softplus(self.steps)                       # (H, max_d) >= 0
        cum = torch.cumsum(s, dim=-1)                    # non-decreasing
        b = torch.cat([torch.zeros(self.n_heads, 1, device=device), -cum], -1)
        d = (torch.arange(WINDOW, device=device) - TARGET_IDX).abs()
        return b[:, d]                                   # (H, WINDOW)


class TargetAttention(nn.Module):
    """Multi-query attention anchored on the target lysine.

    Query 0 is the PLM-conditioned vector (so its weights remain an exact
    per-position attribution, as in v1); the rest are learned probes, which
    stop the pool from being a single 64-d average of all 33 positions.
    """

    def __init__(self, d: int, n_heads: int, n_queries: int, dropout: float):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dk, self.nq = n_heads, d // n_heads, n_queries
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.wo = nn.Linear(d, d)
        self.extra_q = (nn.Parameter(torch.randn(n_queries - 1, d) * 0.02)
                        if n_queries > 1 else None)
        self.bias = MonotonicDistanceBias(n_heads)
        self.do = nn.Dropout(dropout)

    def forward(self, cond, x):
        B, L, D = x.shape
        q = cond.unsqueeze(1)
        if self.extra_q is not None:
            q = torch.cat([q, self.extra_q.unsqueeze(0).expand(B, -1, -1)], 1)
        Q = self.wq(q).view(B, self.nq, self.h, self.dk).transpose(1, 2)
        K = self.wk(x).view(B, L, self.h, self.dk).transpose(1, 2)
        V = self.wv(x).view(B, L, self.h, self.dk).transpose(1, 2)

        logits = (Q @ K.transpose(-2, -1)) / math.sqrt(self.dk)   # (B,H,nq,L)
        logits = logits + self.bias(x.device)[None, :, None, :]
        w = logits.softmax(-1)
        ctx = (self.do(w) @ V).transpose(1, 2).reshape(B, self.nq, D)
        # attribution = query 0 (the PLM-conditioned one), averaged over heads
        attn_q0 = w[:, :, 0, :].mean(1)                           # (B, L)
        return self.wo(ctx), attn_q0


class CAFELys2(nn.Module):
    """CAFE-Lys v2 -- consumes per-residue PLM embeddings for the whole window.

    What changes versus v1, and why:

    1. DUAL-STREAM RESIDUES. Every position carries both a learned token
       embedding and its PLM vector, fused by a learned per-position gate.
       Motivated by ResLysEmbed's own PCA: the first 10 PCs explain ~6% of
       the one-hot window's variance but ~21% of ProtT5's -- the two encode
       genuinely different information, so the model should pick per position
       rather than have one replace the other.

    2. MONOTONIC DISTANCE-DECAY ATTENTION BIAS. Their SHAP finding becomes a
       prior (see MonotonicDistanceBias).

    3. BILINEAR TARGET-CONTEXT COUPLING. A low-rank bilinear form between the
       target residue and each neighbour, because enzyme recognition is
       inherently *relative* to the modified residue -- an additive model
       cannot express "R at +1 matters only when the target environment is
       hydrophobic".

    4. CAPACITY-PRESERVING READOUT. Attention pool + target vector +
       distance-binned means + low-rank positional flatten. v1 regressed
       because a single pooled vector replaced a 936-feature Flatten; this
       keeps the interpretability without paying that cost.
    """

    def __init__(
        self,
        plm_dim: int = 1024,
        win_dim: int | None = None,
        d_model: int = 96,
        dilations: tuple[int, ...] = (1, 2, 4),
        n_heads: int = 4,
        n_queries: int = 4,
        dropout: float = 0.3,
        bil_rank: int = 8,
        flat_ch: int = 8,
        use_tok: bool = True,
        use_bias: bool = True,
        use_bilinear: bool = True,
    ):
        super().__init__()
        self.use_tok, self.use_bilinear = use_tok, use_bilinear
        # the conditioning vector may be PCA-whitened to fewer components
        # than the window stream, which keeps its native PLM width
        win_dim = win_dim or plm_dim

        self.tok_emb = nn.Embedding(VOCAB, d_model)
        self.pos_emb = nn.Embedding(WINDOW, d_model)
        self.res_norm = nn.LayerNorm(win_dim)
        self.res_proj = nn.Linear(win_dim, d_model)
        self.gate = nn.Linear(2 * d_model, d_model)

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(plm_dim), nn.Linear(plm_dim, d_model),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.film = FiLM(d_model, d_model)
        self.blocks = nn.ModuleList(
            [DilatedGLUBlock(d_model, d, dropout) for d in dilations])
        self.norm = nn.LayerNorm(d_model)

        self.attn = TargetAttention(d_model, n_heads, n_queries, dropout)
        if not use_bias:
            for p in self.attn.bias.parameters():
                p.requires_grad_(False)
                nn.init.constant_(p, -20.0)      # softplus(-20) ~ 0 -> flat

        if use_bilinear:
            self.bil_u = nn.Linear(d_model, bil_rank, bias=False)
            self.bil_v = nn.Linear(d_model, bil_rank, bias=False)

        self.flat_proj = nn.Conv1d(d_model, flat_ch, 1)

        feat = (n_queries + 1) * d_model          # attention pool + target
        feat += d_model                           # cond
        feat += len(DIST_BINS) * d_model          # distance-binned means
        feat += WINDOW * flat_ch                  # low-rank positional
        if use_bilinear:
            feat += len(DIST_BINS) * bil_rank
        self.head = nn.Sequential(
            nn.Linear(feat, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        keras_init_(self)
        nn.init.zeros_(self.film.to_gb.weight)
        nn.init.zeros_(self.film.to_gb.bias)

    @staticmethod
    def _bin_pool(t: torch.Tensor) -> torch.Tensor:
        """t: (B, L, C) -> (B, len(DIST_BINS) * C), symmetric about target."""
        d = (torch.arange(WINDOW, device=t.device) - TARGET_IDX).abs()
        outs = []
        for lo, hi in DIST_BINS:
            m = ((d >= lo) & (d <= hi)).float()
            outs.append((t * m[None, :, None]).sum(1) / m.sum().clamp(min=1))
        return torch.cat(outs, dim=1)

    def forward(self, tok, plm, plm_window=None, return_attn: bool = False):
        B = tok.size(0)
        pos = torch.arange(WINDOW, device=tok.device).unsqueeze(0).expand(B, -1)

        h_tok = self.tok_emb(tok) + self.pos_emb(pos)          # (B, L, D)
        if plm_window is None:
            x = h_tok
        else:
            h_plm = self.res_proj(self.res_norm(plm_window))
            if self.use_tok:
                g = torch.sigmoid(self.gate(torch.cat([h_tok, h_plm], -1)))
                x = g * h_plm + (1 - g) * h_tok
            else:
                x = h_plm + self.pos_emb(pos)

        cond = self.cond_proj(plm)                             # (B, D)
        x = self.film(x.transpose(1, 2), cond)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x.transpose(1, 2))                       # (B, L, D)

        ctx, w = self.attn(cond, x)
        tgt = x[:, TARGET_IDX, :]

        parts = [ctx.reshape(B, -1), tgt, cond, self._bin_pool(x),
                 self.flat_proj(x.transpose(1, 2)).flatten(1)]
        if self.use_bilinear:
            inter = self.bil_u(tgt).unsqueeze(1) * self.bil_v(x)   # (B, L, r)
            parts.append(self._bin_pool(inter))

        logits = self.head(torch.cat(parts, dim=1)).squeeze(-1)
        if return_attn:
            return logits, w
        return logits


# --------------------------------------------------------------------------
# Comparator architectures from the same lineage
# --------------------------------------------------------------------------
# These are ports of the three trainable models in the ResLysEmbed study's
# own reproduction notebook (Reproduced Works/). They exist for one purpose:
# to test whether the training-protocol correction is specific to
# ResLysEmbed or a property of the whole sequence+PLM family. Ported
# verbatim, including the oversized Embedding(input_dim=64) in the two
# convolutional models -- rows 21..63 never receive a gradient, so the extra
# ~900 parameters are inert, but changing them would make this a
# re-implementation rather than a reproduction.

class ConvLysEmbed(nn.Module):
    """Port of build_simple_model(): plain two-layer CNN + ProtT5 MLP."""

    def __init__(self, plm_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(64, 21)
        self.c1 = nn.Conv1d(21, 32, 3, padding=1)
        self.c2 = nn.Conv1d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.fc_seq = nn.Linear(64 * 8, 32)          # 33 -> 16 -> 8
        self.fc_plm = nn.Linear(plm_dim, 32)
        self.head = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.do = nn.Dropout(dropout)
        keras_init_(self)

    def forward(self, tok, plm):
        x = self.emb(tok).transpose(1, 2)
        x = self.pool(F.relu(self.c1(x)))
        x = self.pool(F.relu(self.c2(x)))
        x = self.do(F.relu(self.fc_seq(x.flatten(1))))
        p = self.do(F.relu(self.fc_plm(plm)))
        h = self.do(F.relu(self.head(torch.cat([x, p], 1))))
        return self.out(h).squeeze(-1)


class _Inception(nn.Module):
    """Seven parallel branches, 32 channels each -> 224 channels."""

    def __init__(self, c_in: int):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(c_in, 32, k, padding=k // 2) for k in (1, 3, 5, 7, 9, 11)]
        )
        self.pool_conv = nn.Conv1d(c_in, 32, 1)
        self.c_out = 32 * 7

    def forward(self, x):
        outs = [F.relu(c(x)) for c in self.convs]
        # Keras MaxPooling1D(pool_size=2, strides=1, padding='same') pads on
        # the right only; torch pads symmetrically, hence the explicit pad.
        p = F.max_pool1d(F.pad(x, (0, 1), value=float("-inf")), 2, stride=1)
        outs.append(F.relu(self.pool_conv(p)))
        return torch.cat(outs, dim=1)


class InceptLysEmbed(nn.Module):
    """Port of build_inception_model(): multi-scale CNN + ProtT5 MLP."""

    def __init__(self, plm_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(64, 21)
        self.inc = _Inception(21)
        self.pool = nn.MaxPool1d(2)
        self.fc_seq = nn.Linear(self.inc.c_out * 16, 32)     # 33 -> 16
        self.fc_plm = nn.Linear(plm_dim, 32)
        self.head = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.do = nn.Dropout(dropout)
        keras_init_(self)

    def forward(self, tok, plm):
        x = self.emb(tok).transpose(1, 2)
        x = self.pool(self.inc(x))
        x = self.do(F.relu(self.fc_seq(x.flatten(1))))
        p = self.do(F.relu(self.fc_plm(plm)))
        h = self.do(F.relu(self.head(torch.cat([x, p], 1))))
        return self.out(h).squeeze(-1)


class BranchedLysEmbed(nn.Module):
    """Port of build_conv1d_branch / build_ann_branch / build_combined_model.

    This is LMSuccSite's training scheme rather than its exact feature set:
    each stream is trained to predict the label on its own, both streams are
    then frozen, and only the fusion head is trained on the concatenated
    32-d representations. It is included because it is the one comparator
    whose *optimisation* differs from the rest -- if the protocol correction
    still helps here, the effect is not an artefact of end-to-end training.

    `stage` selects which graph `forward` runs, so the three phases reuse the
    ordinary training loop.
    """

    def __init__(self, plm_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 21)
        self.b1 = _ResBlockConcat(21, 32)
        self.b2 = _ResBlockConcat(self.b1.c_out, 64)
        self.pool = nn.MaxPool1d(2)
        self.fc_seq = nn.Linear(self.b2.c_out * 8, 32)
        self.aux_seq = nn.Linear(32, 1)        # stage-1 head, discarded later
        self.fc_plm = nn.Linear(plm_dim, 32)
        self.aux_plm = nn.Linear(32, 1)        # stage-1 head, discarded later
        self.head = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.do = nn.Dropout(dropout)
        self.two_stage = True
        self.stage = "seq"
        keras_init_(self)

    def _seq_feat(self, tok):
        x = self.emb(tok).transpose(1, 2)
        x = self.pool(self.b1(x))
        x = self.pool(self.b2(x))
        return F.relu(self.fc_seq(x.flatten(1)))     # the 'conv_output' tensor

    def _plm_feat(self, plm):
        return F.relu(self.fc_plm(plm))              # the 'ann_output' tensor

    def freeze_branches(self):
        for mod in (self.emb, self.b1, self.b2, self.fc_seq,
                    self.aux_seq, self.fc_plm, self.aux_plm):
            for p in mod.parameters():
                p.requires_grad_(False)

    def forward(self, tok, plm):
        if self.stage == "seq":
            return self.aux_seq(self.do(self._seq_feat(tok))).squeeze(-1)
        if self.stage == "plm":
            return self.aux_plm(self.do(self._plm_feat(plm))).squeeze(-1)
        # joint: branches frozen, only the fusion head learns. Keras applies
        # no dropout to the branch outputs here because the Dropout layers
        # sit after the tensors the combined model taps.
        h = torch.cat([self._seq_feat(tok), self._plm_feat(plm)], 1)
        return self.out(self.do(F.relu(self.head(h)))).squeeze(-1)
