"""Parameter-efficient fine-tuning helpers: LoRA, LoRMA, bottleneck adapters, partial / layer-wise fine-tuning.

All of them leave the Phase-1 weights W0 untouched and add a few new trainable tensors.
  LoRA   : y = W0 x + (alpha/r) * B A x                      (additive low-rank update, Hu et al. 2021)
  LoRMA  : y = (I + (alpha/r) * B A) (W0 x) + b              (MULTIPLICATIVE low-rank update of the weight:
           W' = (I + sBA) W0, B starts at 0 so W' = W0; computed as  y0 + s*B(A(y0))  - cheap, no d x d matrix.)
           Written from the idea of "LoRMA: Low-Rank Multiplicative Adaptation" (arXiv 2506.07621); the "I +" term
           is the rank-inflation trick that stops the update from being limited to rank r.  CHECK this against the paper.
  Adapter: h <- h + W_up( act( W_down(h) ) )   after every transformer block (Pfeiffer-style bottleneck adapter,
           implemented as a forward hook so no Phase-1 code is edited), W_up starts at 0.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get(model, name):
    m = model
    for p in name.split("."):
        m = getattr(m, p)
    return m


def _set(model, name, new):
    parts = name.split(".")
    parent = _get(model, ".".join(parts[:-1])) if len(parts) > 1 else model
    setattr(parent, parts[-1], new)


class LoRALinear(nn.Module):
    """rs=True -> rsLoRA: scale alpha/sqrt(r) instead of alpha/r (keeps the update size stable when r grows)."""
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.05, rs=False):
        super().__init__()
        self.base, self.s = base, (alpha / math.sqrt(r) if rs else alpha / r)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.s * F.linear(F.linear(self.drop(x), self.A.to(x.dtype)), self.B.to(x.dtype))


class LoRMALinear(nn.Module):
    """W' = (I + s B A) W0  ->  y = y0 + s B(A(y0)) + bias,  y0 = W0 x.   A: r x out, B: out x r (B = 0 at start)."""

    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base, self.s = base, alpha / r
        o = base.out_features
        self.A = nn.Parameter(torch.empty(r, o)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(o, r))

    def forward(self, x):
        y0 = F.linear(x, self.base.weight.to(x.dtype))
        y = y0 + self.s * F.linear(F.linear(y0, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y if self.base.bias is None else y + self.base.bias.to(x.dtype)


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)


def apply_linear_wrappers(bb, kind, names, r=8, alpha=16, dropout=0.05):
    """Freeze the whole backbone, then wrap the named nn.Linear layers with LoRA / rsLoRA / LoRMA (kind = 'lora' | 'rslora' | 'lorma')."""
    freeze(bb.model)
    n = 0
    for name in names:
        base = _get(bb.model, name)
        if not isinstance(base, nn.Linear):
            continue
        new = LoRMALinear(base, r, alpha) if kind == "lorma" else LoRALinear(base, r, alpha, dropout, rs=(kind == "rslora"))
        _set(bb.model, name, new); n += 1
    assert n > 0, "no Linear layers wrapped - check the name list"
    return n


class Adapter(nn.Module):
    def __init__(self, d, bottleneck=64, dropout=0.1):
        super().__init__()
        self.down, self.up, self.drop = nn.Linear(d, bottleneck), nn.Linear(bottleneck, d), nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(self.drop(F.gelu(self.down(h))))


def get_blocks(bb):
    if hasattr(bb, "block_modules"):
        return list(bb.block_modules())
    return list(bb.model.blocks)


def add_block_adapters(bb, bottleneck=64, dropout=0.1, every=1):
    """Freeze the backbone and add one adapter after every `every`-th block output (forward hook).
    The adapter lives INSIDE its block (as a child module) so DataParallel replicates it with the block."""
    freeze(bb.model)
    blocks = get_blocks(bb)
    n = 0
    for i, blk in enumerate(blocks):
        if i % every: continue
        blk.add_module("ner_adapter", Adapter(bb.d_model, bottleneck, dropout))

        def hook(mod, inp, out):
            ad = mod.ner_adapter
            if isinstance(out, tuple):
                return (ad(out[0]),) + tuple(out[1:])
            return ad(out)
        blk.register_forward_hook(hook); n += 1
    return n


def partial_finetune(bb, last_k_blocks=4, train_norms=True, train_embeddings=False):
    """Layer-wise partial fine-tuning: freeze everything, then unfreeze the last k blocks (+ final norm)."""
    freeze(bb.model)
    blocks = get_blocks(bb)
    for blk in blocks[-last_k_blocks:]:
        for p in blk.parameters(): p.requires_grad_(True)
    if train_norms:
        for n, p in bb.model.named_parameters():
            if "norm_f" in n or n.startswith("norm.") or n.startswith("ln_f"):
                p.requires_grad_(True)
    if train_embeddings:
        for n, p in bb.model.named_parameters():
            if "embed" in n or "tok" in n.split(".")[0]: p.requires_grad_(True)
    return sum(p.numel() for p in bb.model.parameters() if p.requires_grad)


def layerwise_lr_groups(bb, lr_top, decay=0.85, head_params=(), head_lr=1e-3, wd=0.01):
    """Full fine-tuning with a smaller learning rate for lower blocks: lr_top * decay^(depth from top)."""
    blocks = get_blocks(bb)
    n = len(blocks)
    seen, groups = set(), []
    for i, blk in enumerate(blocks):
        ps = [p for p in blk.parameters() if p.requires_grad]
        for p in ps: seen.add(id(p))
        groups.append(dict(params=ps, lr=lr_top * decay ** (n - 1 - i), weight_decay=wd))
    rest = [p for p in bb.model.parameters() if p.requires_grad and id(p) not in seen]
    groups.append(dict(params=rest, lr=lr_top * decay ** n, weight_decay=wd))
    groups.append(dict(params=list(head_params), lr=head_lr, weight_decay=wd))
    return [g for g in groups if g["params"]]