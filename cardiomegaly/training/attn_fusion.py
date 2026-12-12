"""Attention-based view fusion heads for train_joint.py (EfficientNet-B0, 3 views).

All of them read the shared backbone's final feature map of every view
(B0 at 224 px: 1280 ch x 7x7 = 49 tokens per view) and fuse the VIEWS of one
backbone. Each module returns the fused embedding (B, d) and keeps its
attention from the last forward pass in `self.scores`, a dict of tensors:

  view       (B, V)      share of the fusion attention that goes to each view
                         (sums to 1 over views) -- the per-view score compared
                         across methods
  spatial    (B, V, 49)  attention received by each 7x7 location of each view
                         (sums to 1 over all V*49 tokens), for heatmaps
  extra keys             method-specific (cross-view matrix, per-latent prefs)

  xview       bidirectional spatial cross-view attention (van Tulder et al.,
              MICCAI 2021; ViTAS 2026 does the same frontal<->lateral): the
              tokens of each view query the tokens of the OTHER views only, the
              answer is added back residually, then every view is pooled and the
              views are averaged. Extra score `xview` (B, V, V): row i = how
              view i's queries split their attention over the other views
              (diagonal 0). `view` = attention each view RECEIVES, normalised.
  cls_tf      transformer encoder over all V*49 tokens (+ position and view
              embeddings) with a CLS read-out, i.e. self- and cross-view
              attention jointly (CheXFusion, ICCVW 2023, style). `view` = CLS
              attention mass per view in the last layer; `view_l1` = layer 1.
  bottleneck  fusion-token bottleneck: K learned latent tokens cross-attend to
              all V*49 tokens under ONE softmax (Perceiver-style, the same idea
              as attention bottlenecks / fusion tokens -- views exchange
              information only through the latents), then self-attend; two
              rounds. `view` = latent attention mass per view (last round);
              `latent_view` (B, K, V) = per-latent preference, shows whether
              latents specialise by view.

The pooled gated-attention MIL head (Ilse et al. 2018) stays in
train_joint.ViewAttention; its `view` score is its softmax weight.
"""
import torch
import torch.nn as nn

ATTN_FUSIONS = ["xview", "cls_tf", "bottleneck"]


class TokenEmbed(nn.Module):
    """(B, V, C, h, w) feature maps -> (B, V, h*w, d) tokens."""

    def __init__(self, c, n_views, n_tokens, d):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.proj = nn.Linear(c, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, n_tokens, d))
        self.view_emb = nn.Parameter(torch.zeros(1, n_views, 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.view_emb, std=0.02)

    def forward(self, maps):
        t = maps.flatten(3).transpose(2, 3)  # (B, V, N, C)
        return self.proj(self.norm(t)) + self.pos + self.view_emb


def ffn(d, dropout):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(4 * d, d))


class Block(nn.Module):
    """Pre-norm attention block that returns head-averaged attention weights.
    kv=None -> self-attention on q."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.nq, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = ffn(d, dropout)

    def forward(self, q, kv=None, kv_mask=None):  # kv_mask (B, Lk) True = ignore
        qn = self.nq(q)
        kvn = qn if kv is None else self.nkv(kv)
        o, w = self.attn(qn, kvn, kvn, key_padding_mask=kv_mask,
                         need_weights=True, average_attn_weights=True)
        q = q + o
        return q + self.ff(q), w.float()  # w: (B, Lq, Lk)


class XViewFusion(nn.Module):
    def __init__(self, c, n_views, n_tokens, d=256, heads=4, layers=1, dropout=0.1):
        super().__init__()
        self.v, self.n = n_views, n_tokens
        self.embed = TokenEmbed(c, n_views, n_tokens, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out_dim = d
        self.scores = {}

    def forward(self, maps, keep=None):
        if keep is not None:
            raise NotImplementedError("view dropout: gated / bottleneck only")
        t = self.embed(maps)  # (B, V, N, d)
        b, v, n, d = t.shape
        for blk in self.blocks:
            new, ws = [], []
            for i in range(v):
                others = [j for j in range(v) if j != i]
                kv = t[:, others].reshape(b, -1, d)
                o, w = blk(t[:, i], kv)  # w: (B, N, (V-1)*N)
                new.append(o)
                ws.append(w)
            t = torch.stack(new, dim=1)
        # last layer's attention -> cross-view matrix + received attention
        xv = torch.zeros(b, v, v, device=t.device)
        recv = torch.zeros(b, v, n, device=t.device)
        for i, w in enumerate(ws):
            others = [j for j in range(v) if j != i]
            per_src = w.reshape(b, n, v - 1, n)  # (B, Nq, src view, Nk)
            xv[:, i, others] = per_src.sum(-1).mean(1)
            recv[:, others] += per_src.mean(1)  # mean over queries
        recv = recv / recv.sum(dim=(1, 2), keepdim=True)
        self.scores = {"view": recv.sum(-1), "spatial": recv, "xview": xv}
        return self.norm(t.mean(2)).mean(1)  # pool tokens, then views


class ClsTransformerFusion(nn.Module):
    def __init__(self, c, n_views, n_tokens, d=256, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.v, self.n = n_views, n_tokens
        self.embed = TokenEmbed(c, n_views, n_tokens, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out_dim = d
        self.scores = {}

    def forward(self, maps, keep=None):
        if keep is not None:
            raise NotImplementedError("view dropout: gated / bottleneck only")
        t = self.embed(maps)
        b, v, n, d = t.shape
        x = torch.cat([self.cls.expand(b, -1, -1), t.reshape(b, v * n, d)], dim=1)
        cls_w = []
        for blk in self.blocks:
            x, w = blk(x)
            cls_w.append(w[:, 0, 1:].reshape(b, v, n))  # CLS -> view tokens
        last = cls_w[-1] / cls_w[-1].sum(dim=(1, 2), keepdim=True)  # drop CLS->CLS
        first = cls_w[0].sum(-1)
        self.scores = {"view": last.sum(-1), "spatial": last,
                       "view_l1": first / first.sum(1, keepdim=True)}
        return self.norm(x[:, 0])


class BottleneckFusion(nn.Module):
    def __init__(self, c, n_views, n_tokens, d=256, heads=4, rounds=2, n_latents=8,
                 dropout=0.1):
        super().__init__()
        self.v, self.n = n_views, n_tokens
        self.embed = TokenEmbed(c, n_views, n_tokens, d)
        self.latents = nn.Parameter(torch.zeros(1, n_latents, d))
        nn.init.trunc_normal_(self.latents, std=0.02)
        self.cross = nn.ModuleList(Block(d, heads, dropout) for _ in range(rounds))
        self.self_ = nn.ModuleList(Block(d, heads, dropout) for _ in range(rounds))
        self.norm = nn.LayerNorm(d)
        self.out_dim = d
        self.scores = {}

    def forward(self, maps, keep=None):  # keep: (B, V) bool, False = view dropped
        t = self.embed(maps)
        b, v, n, d = t.shape
        kv = t.reshape(b, v * n, d)
        kv_mask = None if keep is None else (~keep).repeat_interleave(n, dim=1)
        z = self.latents.expand(b, -1, -1)
        for cr, sa in zip(self.cross, self.self_):
            z, w = cr(z, kv, kv_mask)  # w: (B, K, V*N), one softmax over all views
            z, _ = sa(z)
        w = w.reshape(b, -1, v, n)
        self.scores = {"view": w.sum(-1).mean(1), "spatial": w.mean(1),
                       "latent_view": w.sum(-1)}
        return self.norm(z.mean(1))


# default depth per method: xview layers / cls_tf layers / bottleneck rounds
DEFAULT_DEPTH = {"xview": 1, "cls_tf": 2, "bottleneck": 2}


def build_attn_fusion(name, c, n_views, n_tokens, d=256, depth=None, dropout=0.1):
    depth = depth or DEFAULT_DEPTH[name]
    if name == "xview":
        return XViewFusion(c, n_views, n_tokens, d=d, layers=depth, dropout=dropout)
    if name == "cls_tf":
        return ClsTransformerFusion(c, n_views, n_tokens, d=d, layers=depth,
                                    dropout=dropout)
    return BottleneckFusion(c, n_views, n_tokens, d=d, rounds=depth, dropout=dropout)
