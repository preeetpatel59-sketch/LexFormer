import os, re, json, glob, math, time, random, copy, zipfile, pickle, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "Exploration-Lab/CS-781-Capstone"
T0, NPOS = time.time(), 6
GRID = np.arange(0.02, 0.96, 0.02)
TEXT_KEYS = ("text", "case_text", "document", "content", "case")
LABEL_KEYS = ("labels", "label", "statutes", "statute_ids", "y")


def find_file(name, roots=("/kaggle/input", "/kaggle/working", ".")):
    hits = [h for r in roots for h in glob.glob(os.path.join(r, "**", name), recursive=True)
            if "__macosx" not in h.lower() and any(k in h.lower() for k in ("phase_5", "phase5", "lsi"))]
    return min(hits, key=len) if hits else None


def ensure_data(dest="/kaggle/working/phase5_data"):
    names = ["train.json", "dev.json", "test.json"]
    if all(find_file(n) for n in names):
        return {n: find_file(n) for n in names}
    from huggingface_hub import HfApi, hf_hub_download, login
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        tok = os.environ.get("HF_TOKEN")
    login(token=tok)
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    out = {}
    for n in names:
        c = [f for f in files if f.lower().endswith("/" + n) and ("phase_5" in f.lower() or "lsi" in f.lower())]
        assert c, f"{n} not found; files: {files[:20]}"
        out[n] = hf_hub_download(REPO, min(c, key=len), repo_type="dataset", local_dir=dest)
    return out


def load_docs(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [({**v, "id": v.get("id", k)} if isinstance(v, dict) else {"id": k, "text": v}) for k, v in raw.items()]
    print("fields of the first record:", list(raw[0].keys()), flush=True)
    out = []
    for it in raw:
        t = next(it[k] for k in TEXT_KEYS if k in it)
        t = " ".join(map(str, t)) if isinstance(t, list) else str(t)
        y = next((it[k] for k in LABEL_KEYS if k in it and it[k] is not None), None)
        if isinstance(y, str):
            y = re.findall(r"\d+", y)
        y = None if y is None else sorted({int(float(v)) for v in (y if isinstance(y, (list, tuple)) else [y])})
        out.append(dict(id=it.get("id", it.get("case_id")), text=re.sub(r"\s+", " ", t).strip(), y=y))
    return out


_TK, _DT = None, np.int32


def _tok_one(text):
    return np.asarray(_TK.encode(text), dtype=_DT)


class Doc:
    __slots__ = ("id", "y", "head", "tail", "n", "segs", "pos", "soft")

    def chunk(self, i):
        a, s, e = self.segs[i]
        return (self.head if a == 0 else self.tail)[s:e]


def build_doc(id_, ids, W, maxch, first, eos):
    ids = ids if len(ids) else np.asarray([eos], _DT)
    n = len(ids)
    tail, head = (ids, ids[:0]) if n <= maxch * W else (ids[-(maxch - first) * W:], ids[:first * W])
    d = Doc(); d.id, d.y, d.head, d.tail, d.n, d.soft = id_, None, head, tail, n, None
    segs, bounds = [], []
    for s in range(0, len(head), W):
        e = min(s + W, len(head)); segs.append((0, s, e)); bounds.append((s, e))
    t, e = [], len(tail)
    while e > 0:
        s = max(0, e - W); t.append((1, s, e)); e = s
    off = n - len(tail)
    for a, s, e in t[::-1]:
        segs.append((a, s, e)); bounds.append((off + s, off + e))
    m = len(segs)
    pos = np.zeros((m, NPOS), np.float32)
    for i, (s, e) in enumerate(bounds):
        k = m - 1 - i
        pos[i] = (s / n, (n - e) / n, math.log1p(k) / 3, math.log1p(n / W) / 3, float(k == 0), float(i == 0))
    d.segs, d.pos = segs, pos
    return d


def tokenize_docs(raw, tok, cfg, cache):
    global _TK, _DT
    _DT = np.uint16 if getattr(tok, "vocab_size", 10**6) < 65535 else np.int32
    key = hashlib.md5(json.dumps([len(raw), cfg["W"], cfg["maxch"], cfg["first"], raw[0]["id"], raw[-1]["id"], len(raw[0]["text"]), len(raw[-1]["text"])], default=str).encode()).hexdigest()[:10]
    path = f"{cache}.{key}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    _TK = tok
    t0 = time.time()
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool:
            ids = pool.map(_tok_one, [r["text"] for r in raw], chunksize=32)
    except Exception:
        ids = [_tok_one(r["text"]) for r in raw]
    docs = [build_doc(r["id"], a, cfg["W"], cfg["maxch"], cfg["first"], tok.eos_id) for r, a in zip(raw, ids)]
    print(f"tokenised {len(docs)} documents in {time.time() - t0:.0f}s, mean {np.mean([d.n for d in docs]):.0f} tokens", flush=True)
    pickle.dump(docs, open(path, "wb"))
    return docs


def collate(items, pad, dev, tok_mask=0.0, rng=None):
    arrs, bi, ki = [], [], []
    for b, (d, ix) in enumerate(items):
        for j, i in enumerate(ix):
            arrs.append(d.chunk(i)); bi.append(b); ki.append(j)
    N, T = len(arrs), max(len(a) for a in arrs)
    ids = np.full((N, T), pad, np.int64); lens = np.empty(N, np.int64)
    for r, a in enumerate(arrs):
        ids[r, :len(a)] = a; lens[r] = len(a)
    if tok_mask > 0 and rng is not None:
        valid = np.arange(T)[None] < lens[:, None]
        src = np.minimum((rng.random(ids.shape) * lens[:, None]).astype(np.int64), T - 1)
        ids = np.where((rng.random(ids.shape) < tok_mask) & valid, np.take_along_axis(ids, src, 1), ids)
    B, km = len(items), max(len(ix) for _, ix in items)
    pos = np.zeros((B, km, NPOS), np.float32); cm = np.zeros((B, km), bool)
    for b, (d, ix) in enumerate(items):
        pos[b, :len(ix)] = d.pos[ix]; cm[b, :len(ix)] = True
    t = lambda a: torch.from_numpy(a).to(dev)
    return dict(ids=t(ids), lens=t(lens), bi=t(np.array(bi)), ki=t(np.array(ki)), pos=t(pos), cm=t(cm))


class Enc(nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.m, self.bb = bb.model, bb

    def forward(self, ids, lens):
        sh = copy.copy(self.bb); sh.model = self.m
        h = sh.hidden(ids).float()
        mask = (torch.arange(h.size(1), device=h.device)[None] < lens[:, None]).float()
        mean = (h * mask[..., None]).sum(1) / lens[:, None].clamp(min=1)
        return torch.cat([mean, h[torch.arange(h.size(0), device=h.device), (lens - 1).clamp(min=0)]], -1)


class Head(nn.Module):
    def __init__(self, din, K, prior, hid=384, gru=256, drop=0.3):
        super().__init__()
        self.norm, self.drop = nn.LayerNorm(din), nn.Dropout(drop)
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(din, hid), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(NPOS, 32), nn.GELU())
        self.gru = nn.GRU(hid + 32, gru, batch_first=True, bidirectional=True)
        self.att, self.glob = nn.Linear(2 * gru, K), nn.Linear(4 * gru, K)
        self.w = nn.Parameter(torch.randn(K, 2 * gru) * 0.02)
        self.skip = nn.Linear(din, K)
        p = torch.as_tensor(prior, dtype=torch.float32).clamp(1e-4, 0.5)
        self.glob.bias.data = torch.log(p / (1 - p))

    def forward(self, x, pos, cm):
        xn = self.norm(x.float())
        z = torch.cat([self.proj(xn), self.pos(pos)], -1)
        y, _ = self.gru(nn.utils.rnn.pack_padded_sequence(z, cm.sum(1).clamp(min=1).cpu(), batch_first=True, enforce_sorted=False))
        y = self.drop(nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=cm.size(1))[0])
        a = self.att(y).masked_fill(~cm[..., None], -1e4).softmax(1)
        mean = (y * cm[..., None]).sum(1) / cm.sum(1, keepdim=True).clamp(min=1)
        return (torch.einsum("bmk,bmd->bkd", a, y) * self.w).sum(-1) + self.glob(torch.cat([mean, y.masked_fill(~cm[..., None], -1e4).max(1)[0]], -1)) + self.skip(self.drop(xn.masked_fill(~cm[..., None], -1e4).max(1)[0]))


class DocModel(nn.Module):
    def __init__(self, bb, cfg, K, prior):
        super().__init__()
        self.enc, self.head, self.dp = Enc(bb), Head(2 * bb.d_model, K, prior, cfg["hid"], cfg["gru"], cfg["head_dropout"]), None

    def vec(self, ids, lens):
        return (self.dp or self.enc)(ids, lens)

    def forward(self, b):
        v = self.vec(b["ids"], b["lens"])
        x = v.new_zeros(b["cm"].shape[0], b["cm"].shape[1], v.size(-1))
        x[b["bi"], b["ki"]] = v
        return self.head(x, b["pos"], b["cm"])


class Paused(Exception):
    pass


def is_oom(e):
    return "out of memory" in str(e).lower()


@torch.no_grad()
def encode(model, docs, dev, pad, take, cb=32):
    model.eval()
    items = [(di, i, len(d.chunk(i))) for di, d in enumerate(docs) for i in take(len(d.segs))]
    order = sorted(range(len(items)), key=lambda k: items[k][2])
    V, p = [dict() for _ in docs], 0
    while p < len(order):
        part = [items[k] for k in order[p:p + cb]]
        arrs = [docs[di].chunk(i) for di, i, _ in part]
        ids = np.full((len(arrs), max(map(len, arrs))), pad, np.int64); lens = np.array(list(map(len, arrs)), np.int64)
        for r, a in enumerate(arrs):
            ids[r, :len(a)] = a
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                v = model.vec(torch.from_numpy(ids).to(dev), torch.from_numpy(lens).to(dev)).float().cpu().numpy()
        except RuntimeError as e:
            if is_oom(e) and cb > 1:
                torch.cuda.empty_cache(); cb = max(1, cb // 2); continue
            raise
        for r, (di, i, _) in enumerate(part):
            V[di][i] = v[r].astype(np.float16)
        p += len(part)
    return V


def pack(docs, V, sel):
    ix = [[i for i in sel(len(d.segs)) if i in V[k]] or sorted(V[k]) for k, d in enumerate(docs)]
    km, D = max(map(len, ix)), len(next(iter(V[0].values())))
    X = np.zeros((len(docs), km, D), np.float16); P = np.zeros((len(docs), km, NPOS), np.float32); M = np.zeros((len(docs), km), bool)
    for r, (d, ii) in enumerate(zip(docs, ix)):
        for j, i in enumerate(ii):
            X[r, j], P[r, j], M[r, j] = V[r][i], d.pos[i], True
    return X, P, M


@torch.no_grad()
def head_logits(head, X, P, M, dev, bs=256):
    head.eval()
    t = lambda a, s: torch.from_numpy(a[s:s + bs]).to(dev)
    return np.concatenate([head(t(X, s), t(P, s), t(M, s)).float().cpu().numpy() for s in range(0, len(X), bs)])


def spread(k):
    return lambda m: sorted({int(round(x)) for x in np.linspace(0, m - 1, min(m, k))})


MODES = {"all": lambda m: list(range(m)), "first1": lambda m: [0], "first4": lambda m: list(range(min(4, m))),
         "last4": lambda m: list(range(max(0, m - 4), m)), "spread4": spread(4)}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def f1_grid(Y, P):
    Y = Y > 0; out = []
    for t in GRID:
        pr = P >= t; tp = (pr & Y).sum(0)
        out.append(2 * tp / np.maximum(pr.sum(0) + Y.sum(0), 1))
    return np.array(out)


def gmacro(Y, P):
    return float(f1_grid(Y, P)[:, (Y > 0).sum(0) > 0].mean(1).max())


def fit_thr(Y, P, m=8, smooth=1):
    Fg = f1_grid(Y, P); k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    Fg = np.apply_along_axis(lambda c: np.convolve(np.pad(c, smooth, mode="edge"), k, "valid"), 0, Fg)
    sup = (Y > 0).sum(0)
    g = GRID[Fg[:, sup > 0].mean(1).argmax()]
    w = sup / (sup + m)
    return w * GRID[Fg.argmax(0)] + (1 - w) * g


def decide(P, thr, top1=True):
    pr = P >= thr
    if top1:
        e = ~pr.any(1); pr[e, (P / thr)[e].argmax(1)] = True
    return pr


def score(Y, pr):
    Y = Y > 0; tp = (pr & Y).sum(0).astype(float); fp, fn = pr.sum(0) - tp, Y.sum(0) - tp; sup = Y.sum(0) > 0
    f = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return dict(macro_f1=float(f[sup].mean()), macro_p=float((tp / np.maximum(tp + fp, 1))[sup].mean()), macro_r=float((tp / np.maximum(tp + fn, 1))[sup].mean()),
                micro_f1=float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)), subset_acc=float((pr == Y).all(1).mean()), per_label_f1=f.tolist())


def cv_score(Y, P, top1=True, m=8, folds=5):
    idx = np.random.default_rng(0).permutation(len(Y)); pr = np.zeros(Y.shape, bool)
    for f in range(folds):
        te = idx[f::folds]; pr[te] = decide(P[te], fit_thr(Y[np.setdiff1d(idx, te)], P[np.setdiff1d(idx, te)], m), top1)
    return score(Y, pr)["macro_f1"]


def loss_fn(lg, y, pw, kind="bce"):
    if kind == "asl":
        p = lg.sigmoid(); pm = (p - 0.05).clamp(min=0)
        return -(y * F.logsigmoid(lg) + (1 - y) * pm ** 4 * torch.log((1 - pm).clamp(min=1e-6))).mean()
    return F.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)


def pos_weight(Y, power, cap, dev):
    n = Y.sum(0).clip(1)
    return torch.tensor(np.clip(((len(Y) - n) / n) ** power, 1, cap), dtype=torch.float32, device=dev)


def lr_factor(step, warm, total):
    return (step + 1) / warm if step < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))))


def fit_head(tr, dv, cfg, prior, dev, kind="bce", seed=0, epochs=25, lr=1e-3, bs=64, init=None, log=print):
    (X, P, M, Y), (Xd, Pd, Md, Yd) = tr, dv
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    h = init or Head(X.shape[-1], Y.shape[1], prior, cfg["hid"], cfg["gru"], cfg["head_dropout"]).to(dev)
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=0.01)
    pw = pos_weight(Y, cfg["pw_power"], cfg["pw_max"], dev)
    spe = math.ceil(len(X) / bs); total, best, state = epochs * spe, -1.0, None
    step = 0
    for ep in range(epochs):
        h.train(); perm = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            b = perm[s:s + bs]; t = lambda a: torch.from_numpy(a[b]).to(dev)
            x, p, m = t(X), t(P), t(M)
            m = m & (torch.rand(m.shape, device=dev) > cfg["chunk_drop"]); m[:, 0] |= ~m.any(1)
            o = (~m).to(torch.uint8).argsort(dim=1, stable=True)
            x, p, m = x.gather(1, o[..., None].expand(-1, -1, x.size(-1))), p.gather(1, o[..., None].expand(-1, -1, p.size(-1))), m.gather(1, o)
            for g in opt.param_groups:
                g["lr"] = lr * lr_factor(step, 50, total)
            loss = loss_fn(h(x, p, m), t(Y), pw, kind)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(h.parameters(), 1.0); opt.step(); step += 1
        f = gmacro(Yd, sigmoid(head_logits(h, Xd, Pd, Md, dev)))
        if f > best:
            best, state = f, copy.deepcopy(h.state_dict())
    h.load_state_dict(state)
    log(f"  head fit ({kind}, seed {seed}): dev macro-F1 {best:.4f}")
    return h, best


class EMA:
    def __init__(self, params, decay):
        self.p, self.d, self.n = params, decay, 0
        self.e = [p.detach().clone().float() for p in params]

    def update(self):
        self.n += 1
        d = min(self.d, (1 + self.n) / (10 + self.n))
        torch._foreach_mul_(self.e, d)
        torch._foreach_add_(self.e, [p.detach().float() for p in self.p], alpha=1 - d)

    def swap_in(self):
        self.bak = [p.detach().clone() for p in self.p]
        for p, e in zip(self.p, self.e):
            p.data.copy_(e.to(p.dtype))

    def restore(self):
        for p, b in zip(self.p, self.bak):
            p.data.copy_(b)


def hms(s):
    s = int(max(0, s)); return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def tstate(model, params):
    ids = {id(p) for p in params}
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if id(p) in ids}


def load_tstate(model, st):
    sd = dict(model.named_parameters())
    for n, v in st.items():
        sd[n].data.copy_(v.to(sd[n].dtype))


def train(model, tr, dv, cfg, groups, unfreeze, unfreeze_fn, dev, pad, name, work, log=print):
    use_amp = dev == "cuda"
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=cfg["wd"])
    base = [g["lr"] * cfg.get("lr_scale", 1.0) for g in groups]
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["init_scale"], enabled=use_amp)
    ema = EMA(params, cfg["ema"])
    Ytr = np.stack([d.y for d in tr]); pw = pos_weight(Ytr, cfg["pw_power"], cfg["pw_max"], dev)
    if torch.cuda.device_count() > 1:
        object.__setattr__(model, "dp", nn.DataParallel(model.enc))
    bsz, mb = cfg["batch_docs"], cfg["mb"]
    spe = math.ceil(len(tr) / bsz); total = spe * cfg["epochs"]
    warm = max(1, int(cfg["warmup"] * total))
    ck = os.path.join(work, f"{name}.resume.pt")
    cand = [c for c in [ck] + glob.glob(f"/kaggle/input/**/{name}.resume.pt", recursive=True) + glob.glob(f"/kaggle/input/**/{name}.resume.pt/**/*", recursive=True) if os.path.isfile(c)]
    step, best, best_state, hist, used, cal_k = 0, -1.0, None, [], 0.0, -2
    if cand:
        try:
            c = torch.load(cand[0], map_location="cpu", weights_only=False)
            load_tstate(model, c["state"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
            for e, s in zip(ema.e, c["ema"]):
                e.copy_(s)
            ema.n, step, best, best_state, hist, total, used = c["ema_n"], c["step"], c["best"], c["best_state"], c["hist"], c["total"], c.get("used", 0.0)
            log(f"resumed at step {step}/{total}")
        except Exception as e:
            log(f"resume failed: {str(e)[:100]}"); step, best, best_state, hist, used = 0, -1.0, None, [], 0.0
    ev_docs = dv
    if len(dv) > cfg["eval_docs"]:
        ev_docs = [dv[i] for i in sorted(np.random.default_rng(0).choice(len(dv), cfg["eval_docs"], replace=False))]
    Yev = np.stack([d.y for d in ev_docs])
    max_s, sess_s = cfg["max_hours"] * 3600, cfg.get("session_hours", cfg["max_hours"]) * 3600
    cur_k, nskip, lr_mult, rollbacks, bad_n = -1, 0, 1.0, 0, 0
    t_sess, step0, t_save, t_ev, pstd = time.time(), step, time.time(), 0.0, 0.0
    stage_t, stage_s, stage_ev, gn_sum, gn_n, loss_sum, loss_n, recent = t_sess, step, 0.0, 0.0, 0, 0.0, 0, []
    name_of = {id(p): n for n, p in model.named_parameters()}
    ev_every = max(1, total // cfg["evals"])

    def quick_eval():
        nonlocal t_ev, pstd
        t = time.time(); ema.swap_in()
        try:
            V = encode(model, ev_docs, dev, pad, spread(cfg["eval_ch"]), cfg["cb"])
            p = sigmoid(head_logits(model.head, *pack(ev_docs, V, MODES["all"]), dev)); pstd = float(p.std(0).mean())
            f, st = gmacro(Yev, p), tstate(model, params)
        finally:
            ema.restore()
        t_ev += time.time() - t
        return f, st

    model.train()
    if cfg.get("continue") and best_state is None:
        model.eval(); best, best_state = quick_eval(); model.train(); log(f"  starting point (loaded weights): dev macro-F1 {best:.4f}")
    while step < total:
        ep = step // spe
        perm = np.random.default_rng(cfg["seed"] * 100003 + ep).permutation(len(tr))
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=total, initial=step, desc="train", mininterval=60, dynamic_ncols=True)
        except Exception:
            bar = None
        for bi in range(step - ep * spe, spe):
            if step >= total:
                break
            if unfreeze:
                k = [kk for f, kk in unfreeze if step / max(1, total) >= f][-1]
                if k != cur_k:
                    unfreeze_fn(k); cur_k = k; stage_t, stage_s, stage_ev = time.time(), step, t_ev; log(f"  unfrozen top {k} blocks at step {step}")
            lr_f = (lr_factor(step, warm, total) * min(1.0, 0.05 + (step - stage_s + 1) / cfg["ramp_steps"]) if step > warm else lr_factor(step, warm, total)) * lr_mult
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * lr_f
            rng = np.random.default_rng((cfg["seed"] * 100003 + ep) * 7919 + bi)
            items = []
            for di in perm[bi * bsz:(bi + 1) * bsz]:
                d = tr[di]; m = len(d.segs); k = int(rng.integers(cfg["k_lo"], cfg["k_hi"] + 1))
                items.append((d, list(range(m)) if m <= k else sorted(rng.choice(m, k, replace=False).tolist())))
            y_all = torch.tensor(np.stack([d.y for d, _ in items]), device=dev)
            z_all = torch.tensor(np.stack([d.soft for d, _ in items]), device=dev) if cfg["kd_alpha"] > 0 else None
            while True:
                try:
                    run = 0.0
                    for s in range(0, len(items), mb):
                        b = collate(items[s:s + mb], pad, dev, cfg["tok_mask"], rng)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            lg = model(b).float()
                        ce = loss_fn(lg, y_all[s:s + mb], pw, cfg["loss"])
                        if z_all is not None:
                            T = cfg["kd_T"]
                            kd = F.binary_cross_entropy_with_logits(lg / T, torch.sigmoid(z_all[s:s + mb] / T)) * T * T
                            ce = (1 - cfg["kd_alpha"]) * ce + cfg["kd_alpha"] * kd
                        loss = ce * len(items[s:s + mb]) / len(items)
                        scaler.scale(loss).backward(); run += float(loss.detach())
                    break
                except RuntimeError as e:
                    if is_oom(e) and mb > 1:
                        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); mb = max(1, mb // 2); log(f"  out of memory -> {mb} documents per micro-batch")
                        continue
                    raise
            scaler.unscale_(opt); gn = float(nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], cfg["clip"]))
            if math.isfinite(gn):
                gn_sum += gn; gn_n += 1
            loss_sum += run; loss_n += 1
            sc0 = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); ema.update(); step += 1
            nskip += scaler.get_scale() < sc0; recent = (recent + [scaler.get_scale() < sc0])[-100:]
            if step == cfg["sanity_step"] and np.mean(recent) > 0.4:
                raise RuntimeError("most optimizer steps were skipped (inf/NaN gradients): training is not updating the weights")
            if bar is not None:
                bar.update(1)
            el = used + time.time() - T0
            if cal_k != cur_k and step - stage_s >= cfg["cal_steps"]:
                cal_k = cur_k
                sps = (time.time() - stage_t - (t_ev - stage_ev)) / (step - stage_s)
                allow = (cfg["train_frac"] * max_s - el) / (sps * 1.1)
                if step + allow < total:
                    total = max(warm + 50, int(step + allow)); ev_every = max(1, total // cfg["evals"]); log(f"  time budget: {sps:.2f}s/step -> total steps reduced to {total}")
                else:
                    log(f"  {sps:.2f}s/step, projected training time {hms((total - step) * sps * 1.1)}")
            stop = el > cfg["stop_frac"] * max_s
            pause = (time.time() - T0 > 0.93 * sess_s) and step < total and not stop
            if step % ev_every == 0 or step >= total or stop:
                model.eval(); f, st = quick_eval(); model.train()
                if f > best:
                    best, best_state = f, st
                tl, gnm = loss_sum / max(1, loss_n), gn_sum / max(1, gn_n); loss_sum, loss_n, gn_sum, gn_n = 0.0, 0, 0.0, 0
                hist.append(dict(step=step, epoch=step / spe, dev_macro_f1=f, loss=tl, grad_norm=gnm, lr_mult=lr_mult, skipped=int(nskip), prob_std=pstd))
                log(f"  step {step}/{total} (epoch {step / spe:.2f}) dev macro-F1 {f:.4f} best {best:.4f} | loss {tl:.4f} grad {gnm:.2f} lr x{lr_mult:g} | prob std {pstd:.4f} skipped {int(nskip)} | ETA {hms((total - step) * (time.time() - t_sess - t_ev) / max(1, step - step0))}")
                if f < best - cfg["drop_tol"] and best_state is not None and step < total:
                    if rollbacks < cfg["max_rollbacks"]:
                        load_tstate(model, best_state)
                        for p, e in zip(params, ema.e):
                            e.copy_(best_state[name_of[id(p)]].float())
                        opt.state.clear(); scaler.update(4096.0 if use_amp else 1.0); lr_mult *= 0.5; rollbacks += 1; stage_s = step
                        log(f"  rolled back to the best weights (dev {best:.4f}); learning rates now x{lr_mult:g} (rollback {rollbacks})")
                    else:
                        log("  dev score keeps falling: stopping and keeping the best weights"); total = step
                elif len(hist) >= cfg["patience"] and max(h["dev_macro_f1"] for h in hist[-cfg["patience"]:]) <= best - 1e-9 and step > 0.6 * total:
                    log("  no dev improvement for several evaluations: stopping"); total = step
            if (time.time() - t_save > cfg["save_every"] and step < total) or (stop and step < total) or pause:
                torch.save(dict(state=tstate(model, params), opt=opt.state_dict(), scaler=scaler.state_dict(), ema=[e.cpu() for e in ema.e], ema_n=ema.n,
                                step=step, best=best, best_state=best_state, hist=hist, total=total, used=el), ck + ".tmp")
                os.replace(ck + ".tmp", ck); t_save = time.time()
            if pause:
                raise Paused(f"session time is nearly over: progress saved at step {step}/{total}. Run this notebook again with this run's output attached as an input to continue")
            if stop:
                log("  time limit reached: stopping training"); total = step
                break
        if bar is not None:
            bar.close()
    if best_state is None:
        ema.swap_in(); best_state = tstate(model, params); ema.restore()
    if os.path.exists(ck):
        os.remove(ck)
    return best_state, hist, params


def write_zip(path, preds):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(preds))
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["prediction.json"]


def make_preds(ids, pr, labels):
    assert len(ids) == len(set(map(str, ids))) == len(pr)
    return [{"id": i, "pred": [int(labels[j]) for j in np.flatnonzero(r)]} for i, r in zip(ids, pr)]


def multihot(raw, index):
    Y = np.zeros((len(raw), len(index)), np.float32)
    for r, it in enumerate(raw):
        for l in it["y"] or []:
            if l in index:
                Y[r, index[l]] = 1
    return Y


def _cat(a, b):
    km = max(a[0].shape[1], b[0].shape[1])
    pd = lambda x: x if x.shape[1] == km else np.pad(x, [(0, 0), (0, km - x.shape[1])] + [(0, 0)] * (x.ndim - 2))
    return tuple(np.concatenate([pd(x), pd(y)]) for x, y in zip(a, b))


def cv_refit(enc, Yt, Yd, cfg, prior, dev, log=print):
    folds = cfg.get("refit_folds", 4); idx = np.random.default_rng(0).permutation(len(Yd))
    D, T = np.zeros(Yd.shape, np.float32), np.zeros((len(enc["test"][0]), Yd.shape[1]), np.float32)
    runs = [(kd, s) for kd in cfg["refit_losses"] for s in range(cfg["refit_seeds"])]
    for f in range(folds):
        te = np.sort(idx[f::folds]); tr = np.setdiff1d(idx, te)
        dte = tuple(a[te] for a in enc["dev"]); full = (*_cat(enc["train"], tuple(a[tr] for a in enc["dev"])), np.concatenate([Yt, Yd[tr]]))
        for kd, s in runs:
            h = fit_head(full, (*dte, Yd[te]), cfg, prior, dev, kind=kd, seed=s + 10 * f, epochs=cfg["refit_epochs"], log=log)[0]
            D[te] += head_logits(h, *dte, dev) / len(runs); T += head_logits(h, *enc["test"], dev) / (len(runs) * folds)
        del full
    return {"dev": D, "test": T}


def main(name, A, ckpt, tokf, build, cfg, out, work, teacher_dir=None, log=print):
    os.makedirs(out, exist_ok=True); os.makedirs(work, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    paths = ensure_data()
    raw = {k: load_docs(paths[k + ".json"]) for k in ("train", "dev", "test")}
    if cfg["smoke"]:
        raw = {k: v[:cfg["smoke"]] for k, v in raw.items()}
    th = lambda r: hashlib.md5(" ".join(str(r["text"]).split()).encode()).hexdigest()
    tid, tx = {str(r["id"]) for r in raw["test"]}, {th(r) for r in raw["test"]}
    log(f"overlap with test: dev by id {sum(str(r['id']) in tid for r in raw['dev'])}, dev by text {sum(th(r) in tx for r in raw['dev'])}, train by id {sum(str(r['id']) in tid for r in raw['train'])}, train by text {sum(th(r) in tx for r in raw['train'])}")
    keep = [r for r in raw["dev"] if str(r["id"]) not in tid and th(r) not in tx]
    if len(keep) != len(raw["dev"]):
        log(f"removed {len(raw['dev']) - len(keep)} dev documents that are also test cases"); raw["dev"] = keep
    labels = sorted({l for r in raw["train"] for l in r["y"]}); index = {l: j for j, l in enumerate(labels)}; K = len(labels)
    unseen = sum(l not in index for r in raw["dev"] for l in r["y"])
    log({k: len(v) for k, v in raw.items()}, f"{K} statute labels in train; dev labels not in train: {unseen}; mean labels per train doc {np.mean([len(r['y']) for r in raw['train']]):.2f}")
    tok = A.load_tokenizer(tokf); pad = tok.pad_id
    docs = {k: tokenize_docs(raw[k], tok, cfg, os.path.join(work, f"{name}_{k}")) for k in raw}
    Y = {k: multihot(raw[k], index) for k in ("train", "dev")}
    for k in Y:
        for d, y in zip(docs[k], Y[k]):
            d.y = y
    prior = Y["train"].mean(0)
    bb, groups_fn, uf = build()
    model = DocModel(bb, cfg, K, prior).to(dev)
    groups = groups_fn(model)
    sched, ufn = uf if uf else (None, None)
    ntr, nall = sum(p.numel() for g in groups for p in g["params"]), sum(p.numel() for p in model.parameters())
    log(f"{name}: trainable parameters {ntr:,} of {nall:,}")
    if teacher_dir:
        fs = glob.glob(os.path.join(teacher_dir, "**", "*_train_logits.npz"), recursive=True)
        if not fs:
            for z in glob.glob(os.path.join(teacher_dir, "**", "*_ALL_outputs.zip"), recursive=True):
                zipfile.ZipFile(z).extractall(os.path.join(work, "teacher"))
            fs = glob.glob(os.path.join(work, "teacher", "**", "*_train_logits.npz"), recursive=True)
        assert fs, "teacher logits (*_train_logits.npz) not found"
        t = np.load(fs[0], allow_pickle=True); log(f"teacher file {fs[0]} ({len(fs)} found)")
        assert [int(x) for x in t["labels"]] == labels, "teacher label set differs from this run"
        row = {str(i): r for r, i in enumerate(t["ids"])}
        for d in docs["train"]:
            d.soft = t["z"][row[str(d.id)]].astype(np.float32)
    if cfg["lp_docs"]:
        sub = [docs["train"][i] for i in np.random.default_rng(1).permutation(len(docs["train"]))[:cfg["lp_docs"]]]
        log(f"linear-probe start: training the head on {len(sub)} documents with the frozen backbone")
        Vs, Vd = encode(model, sub, dev, pad, spread(cfg["k_hi"]), cfg["cb"]), encode(model, docs["dev"][:cfg["eval_docs"]], dev, pad, spread(cfg["k_hi"]), cfg["cb"])
        model.head, _ = fit_head((*pack(sub, Vs, MODES["all"]), np.stack([d.y for d in sub])), (*pack(docs["dev"][:cfg["eval_docs"]], Vd, MODES["all"]), Y["dev"][:cfg["eval_docs"]]),
                                 cfg, prior, dev, init=model.head, epochs=cfg["lp_epochs"], log=log)
        del Vs, Vd
    t_train = time.time()
    sk = glob.glob(f"/kaggle/input/**/{cfg.get('init_name', name)}_best_trainable.pt", recursive=True)
    if cfg["skip_train"] and sk:
        best_state, hist, params = torch.load(sk[0], map_location="cpu"), [], []
        load_tstate(model, best_state); log(f"skipping training: loaded {sk[0]}")
    else:
        if cfg.get("continue") and sk:
            load_tstate(model, torch.load(sk[0], map_location="cpu")); log(f"continuing from {sk[0]}")
        try:
            best_state, hist, params = train(model, docs["train"], docs["dev"], cfg, groups, sched, ufn, dev, pad, name, work, log)
        except Paused as e:
            log(str(e)); return None
        torch.save(best_state, os.path.join(out, f"{name}_best_trainable.pt"))
        load_tstate(model, best_state)
    train_secs = time.time() - t_train
    summary = dict(name=name, labels=labels, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}, trainable_params=ntr, total_params=nall,
                   backbone_params=int(bb.n_params), model_mb_fp32=nall * 4 / 2**20, train_seconds=train_secs, history=hist,
                   peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0)
    enc = {}
    for k in ("train", "dev", "test"):
        t = time.time(); enc[k] = pack(docs[k], encode(model, docs[k], dev, pad, MODES["all"], cfg["cb"]), MODES["all"])
        summary[f"encode_seconds_per_doc_{k}"] = (time.time() - t) / len(docs[k])
    Yt, Yd = Y["train"], Y["dev"]
    logits = {"ft": {k: head_logits(model.head, *enc[k], dev) for k in ("train", "dev", "test")}}
    dvp = logits["ft"]["dev"]
    log(f"[ft] dev macro-F1 with one global threshold {gmacro(Yd, sigmoid(dvp)):.4f}")
    summary["chunk_mode_ablation"] = {}
    del model, bb
    torch.cuda.empty_cache()
    ref = cv_refit(enc, Yt, Yd, cfg, prior, dev, log)
    logits["refit"] = ref; logits["blend"] = {k: (logits["ft"][k] + ref[k]) / 2 for k in ("dev", "test")}
    dev_ids, test_ids = [d.id for d in docs["dev"]], [d.id for d in docs["test"]]
    for cand, L in logits.items():
        Pd, Pt = sigmoid(L["dev"]), sigmoid(L["test"])
        cvs = {t1: cv_score(Yd, Pd, t1) for t1 in (True, False)}; top1 = max(cvs, key=cvs.get)
        thr = fit_thr(Yd, Pd); m = score(Yd, decide(Pd, thr, top1))
        summary[cand] = dict(top1=top1, cv_macro_f1=cvs[top1], cv_without_top1=cvs[not top1], dev_in_sample={k: v for k, v in m.items() if k != "per_label_f1"},
                             global_thr_macro_f1=gmacro(Yd, Pd), at_0_5=score(Yd, Pd >= 0.5)["macro_f1"], per_label_thr_macro_f1=score(Yd, decide(Pd, thr, False))["macro_f1"])
        log(f"[{cand}] dev macro-F1: cv {cvs[top1]:.4f} | in-sample {m['macro_f1']:.4f} (P {m['macro_p']:.3f} R {m['macro_r']:.3f}) micro {m['micro_f1']:.4f} subset {m['subset_acc']:.4f} | @0.5 {summary[cand]['at_0_5']:.4f} | global thr {summary[cand]['global_thr_macro_f1']:.4f} | top-1 rule {top1}")
        np.savez_compressed(os.path.join(out, f"{name}_preds_{cand}.npz"), dev_ids=np.array(dev_ids, dtype=str), dev_p=Pd.astype(np.float16), dev_y=Yd.astype(bool),
                            test_ids=np.array(test_ids, dtype=str), test_ids_json=np.array(json.dumps(test_ids)), test_p=Pt.astype(np.float16), labels=np.array(labels))
        write_zip(os.path.join(out, f"{name}_{cand}_submission.zip"), make_preds(test_ids, decide(Pt, thr, top1), labels))
        if cand == "ft":
            pr = decide(Pd, thr, top1); f1 = np.array(m["per_label_f1"]); ntr_l = Yt.sum(0)
            summary["per_label"] = [dict(label=labels[j], train=int(ntr_l[j]), dev=int(Yd[:, j].sum()), f1=float(f1[j])) for j in range(K)]
            q = np.quantile(ntr_l, [1 / 3, 2 / 3])
            summary["macro_f1_by_train_frequency"] = {nm: float(f1[(Yd.sum(0) > 0) & s].mean()) for nm, s in (("rare", ntr_l <= q[0]), ("mid", (ntr_l > q[0]) & (ntr_l <= q[1])), ("frequent", ntr_l > q[1]))}
            miss, fp = (Yd > 0) & ~pr, pr & (Yd == 0); pairs = {}
            for i in range(len(Yd)):
                for a in np.flatnonzero(miss[i]):
                    for b in np.flatnonzero(fp[i]):
                        pairs[(labels[a], labels[b])] = pairs.get((labels[a], labels[b]), 0) + 1
            summary["most_confused_missed_vs_predicted"] = [dict(missed=a, predicted_instead=b, docs=c) for (a, b), c in sorted(pairs.items(), key=lambda x: -x[1])[:15]]
            log("macro-F1 by training frequency:", summary["macro_f1_by_train_frequency"])
    if cfg["dump_train"]:
        np.savez_compressed(os.path.join(out, f"{name}_train_logits.npz"), ids=np.array([d.id for d in docs["train"]], dtype=str), z=logits["ft"]["train"].astype(np.float16), labels=np.array(labels))
    json.dump(summary, open(os.path.join(out, f"{name}_summary.json"), "w"), indent=1, default=float)
    for f in glob.glob(os.path.join(work, "*.pkl")):
        os.remove(f)
    zp = os.path.join(out, f"{name}_ALL_outputs.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(out, "*"))):
            if os.path.isfile(f) and not f.endswith("_ALL_outputs.zip") and "phase5_data" not in f:
                z.write(f, os.path.basename(f))
    log(zp, f"{os.path.getsize(zp) / 1e6:.1f} MB", "total time", hms(time.time() - T0))
    return summary


def default_groups(model, head_lr, peft_lr, wd=0.01):
    bbp = [p for p in model.enc.parameters() if p.requires_grad]
    g = [dict(params=list(model.head.parameters()), lr=head_lr, weight_decay=wd)]
    return g + [dict(params=bbp, lr=peft_lr, weight_decay=wd)] if bbp else g