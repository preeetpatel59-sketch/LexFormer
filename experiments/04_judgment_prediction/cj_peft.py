import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def get_blocks(bb):
    return list(bb.block_modules()) if hasattr(bb, "block_modules") else list(bb.model.blocks)


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)


class LoRMALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.out_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y0 = F.linear(x, self.base.weight.to(x.dtype))
        y = y0 + self.s * F.linear(F.linear(y0, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y if self.base.bias is None else y + self.base.bias.to(x.dtype)


def apply_lorma(bb, names, r=8, alpha=16):
    freeze(bb.model)
    n = 0
    for name in names:
        parent = bb.model
        *path, leaf = name.split(".")
        for p in path:
            parent = getattr(parent, p)
        base = getattr(parent, leaf)
        if isinstance(base, nn.Linear):
            setattr(parent, leaf, LoRMALinear(base, r, alpha))
            n += 1
    assert n > 0, "no Linear layers wrapped"
    return n


def is_final_norm(name):
    return "norm_f" in name or name.startswith("norm.") or name.startswith("ln_f")


def layerwise_lr_groups(bb, lr_top, decay=0.85, head_params=(), head_lr=1e-3, wd=0.01):
    blocks = get_blocks(bb)
    n, seen, groups = len(blocks), set(), []
    for i, blk in enumerate(blocks):
        ps = [p for p in blk.parameters() if p.requires_grad]
        seen.update(id(p) for p in ps)
        groups.append(dict(params=ps, lr=lr_top * decay ** (n - 1 - i), weight_decay=wd))
    rest = [p for p in bb.model.parameters() if p.requires_grad and id(p) not in seen]
    groups.append(dict(params=rest, lr=lr_top * decay ** n, weight_decay=wd))
    groups.append(dict(params=list(head_params), lr=head_lr, weight_decay=wd))
    return [g for g in groups if g["params"]]


def partial_groups(bb, top_k, lr_top, decay, head_params, head_lr, wd=0.01):
    freeze(bb.model)
    groups = [dict(params=list(blk.parameters()), lr=lr_top * decay ** i, weight_decay=wd) for i, blk in enumerate(reversed(get_blocks(bb)[-top_k:]))]
    norm = [p for n, p in bb.model.named_parameters() if is_final_norm(n)]
    for p in norm:
        p.requires_grad_(True)
    if norm:
        groups.append(dict(params=norm, lr=lr_top, weight_decay=0.0))
    groups.append(dict(params=list(head_params), lr=head_lr, weight_decay=wd))
    return groups


def set_unfrozen(bb, k):
    for j, blk in enumerate(reversed(get_blocks(bb))):
        for p in blk.parameters():
            p.requires_grad_(j < k)


class CkptBlock(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    @property
    def attn(self):
        return self.blk.attn

    def forward(self, *a):
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self.blk, *a, use_reentrant=False)
        return self.blk(*a)


def checkpoint_blocks(bb):
    for i, blk in enumerate(bb.model.blocks):
        bb.model.blocks[i] = CkptBlock(blk)