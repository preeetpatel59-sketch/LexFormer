import os, re, json, glob, math, time, random, copy, zipfile, pickle, hashlib, threading
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "Exploration-Lab/CS-781-Capstone"
T0 = time.time()
NPOS = 6


def find_file(name, roots=("/kaggle/input", "/kaggle/working", ".")):
    hits = []
    for r in roots:
        for h in glob.glob(os.path.join(r, "**", name), recursive=True):
            low = h.lower()
            if "__macosx" not in low and ("phase_4" in low or "phase4" in low or "cjpe" in low):
                hits.append(h)
    return sorted(hits, key=len)[0] if hits else None


def ensure_data(dest="/kaggle/working/phase4_data"):
    names = ["train.json", "dev.json", "test.json"]
    if all(find_file(n) for n in names):
        return {n: find_file(n) for n in names}
    from huggingface_hub import HfApi, hf_hub_download, login
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        tok = os.environ.get("HF_TOKEN")
    if not tok:
        import getpass
        tok = getpass.getpass("HF token: ")
    login(token=tok)
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    os.makedirs(dest, exist_ok=True)
    out = {}
    for n in names:
        c = [f for f in files if f.lower().endswith("/" + n) and ("phase_4" in f.lower() or "cjpe" in f.lower())]
        if not c:
            raise RuntimeError(f"{n} not found; files: {files[:20]}")
        out[n] = hf_hub_download(REPO, sorted(c, key=len)[0], repo_type="dataset", local_dir=dest)
    return out


LABEL_KEYS = ("label", "labels", "y", "outcome", "decision", "judgment", "judgement", "target")
TEXT_KEYS = ("text", "case_text", "document", "content", "case")


def load_docs(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [({**v, "id": v.get("id", k)} if isinstance(v, dict) else {"id": k, "text": v}) for k, v in raw.items()]
    out = []
    print("fields of the first record:", list(raw[0].keys()), flush=True)
    for it in raw:
        tk = next(k for k in TEXT_KEYS if k in it)
        t = it[tk]
        t = " ".join(map(str, t)) if isinstance(t, list) else str(t)
        lk = next((k for k in LABEL_KEYS if k in it and it[k] is not None), None)
        y = None if lk is None else int(float(it[lk]))
        out.append(dict(id=it["id"], text=re.sub(r"\s+", " ", t).strip(), y=y))
    return out


_TK = None


_DT = np.int32


def _tok_one(text):
    return np.asarray(_TK.encode(text), dtype=_DT)


class Doc:
    __slots__ = ("id", "y", "head", "tail", "n", "segs", "pos", "soft")

    def chunk(self, i):
        a, s, e = self.segs[i]
        return (self.head if a == 0 else self.tail)[s:e]


def build_doc(id_, y, ids, W, maxch, first, eos):
    ids = ids if len(ids) else np.asarray([eos], _DT)
    n = len(ids)
    if n <= maxch * W:
        tail, head = ids, ids[:0]
    else:
        tail, head = ids[-(maxch - first) * W:], ids[:first * W]
    d = Doc(); d.id, d.y, d.head, d.tail, d.n, d.soft = id_, y, head, tail, n, None
    segs, bounds = [], []
    for s in range(0, len(head), W):
        e = min(s + W, len(head)); segs.append((0, s, e)); bounds.append((s, e))
    t = []
    e = len(tail)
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
    texts = [r["text"] for r in raw]
    t0 = time.time()
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool:
            ids = pool.map(_tok_one, texts, chunksize=32)
    except Exception:
        ids = [_tok_one(t) for t in texts]
    docs = [build_doc(r["id"], r["y"], a, cfg["W"], cfg["maxch"], cfg["first"], tok.eos_id) for r, a in zip(raw, ids)]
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
        T = h.size(1)
        mask = (torch.arange(T, device=h.device)[None] < lens[:, None]).float()
        mean = (h * mask[..., None]).sum(1) / lens[:, None].clamp(min=1)
        last = h[torch.arange(h.size(0), device=h.device), (lens - 1).clamp(min=0)]
        return torch.cat([mean, last], -1)


class Head(nn.Module):
    def __init__(self, din, hid=384, gru=256, drop=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(din)
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(din, hid), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(NPOS, 32), nn.GELU())
        self.gru = nn.GRU(hid + 32, gru, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * gru, 1)
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * gru, 1))

    def forward(self, x, pos, cm, att=False):
        z = torch.cat([self.proj(self.norm(x)), self.pos(pos)], -1)
        lens = cm.sum(1).clamp(min=1).cpu()
        y, _ = self.gru(nn.utils.rnn.pack_padded_sequence(z, lens, batch_first=True, enforce_sorted=False))
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=cm.size(1))
        a = self.att(y).squeeze(-1).masked_fill(~cm, -1e4).softmax(-1)
        pooled = (a.unsqueeze(-1) * y).sum(1)
        last = y[torch.arange(y.size(0), device=y.device), (cm.sum(1) - 1).clamp(min=0)]
        lg = self.out(torch.cat([pooled, last], -1)).squeeze(-1)
        return (lg, a) if att else lg


class DocModel(nn.Module):
    def __init__(self, bb, cfg):
        super().__init__()
        self.enc, self.head = Enc(bb), Head(2 * bb.d_model, cfg["hid"], cfg["gru"], cfg["head_dropout"])
        self.dp = None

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


def sel_modes(m):
    return {"all": list(range(m)), "last1": list(range(m - 1, m)), "last2": list(range(max(0, m - 2), m)), "last4": list(range(max(0, m - 4), m)),
            "last8": list(range(max(0, m - 8), m)), "first1": [0], "first2": list(range(min(2, m))), "first4": list(range(min(4, m))),
            "middle": list(range(2, m - 2)) if m > 4 else list(range(m)), "no_last": list(range(max(1, m - 1))), "no_last2": list(range(max(1, m - 2)))}


@torch.no_grad()
def encode_vectors(model, docs, dev, pad, take, cb=32, log=None):
    model.eval()
    items = []
    for di, d in enumerate(docs):
        m = len(d.segs)
        for i in take(m):
            items.append((di, i, len(d.chunk(i))))
    order = sorted(range(len(items)), key=lambda k: items[k][2])
    V = [dict() for _ in docs]
    p, cb0 = 0, cb
    while p < len(order):
        part = [items[k] for k in order[p:p + cb]]
        arrs = [docs[di].chunk(i) for di, i, _ in part]
        T = max(len(a) for a in arrs)
        ids = np.full((len(arrs), T), pad, np.int64); lens = np.empty(len(arrs), np.int64)
        for r, a in enumerate(arrs):
            ids[r, :len(a)] = a; lens[r] = len(a)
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


@torch.no_grad()
def head_probs(model, docs, V, dev, sel, att=False, bs=256):
    model.eval()
    lg_all, att_acc = np.zeros(len(docs), np.float32), {}
    for s in range(0, len(docs), bs):
        part = list(range(s, min(len(docs), s + bs)))
        ixs = []
        for di in part:
            avail = sorted(V[di])
            pick = [i for i in sel(len(docs[di].segs)) if i in V[di]] or avail
            ixs.append(pick)
        km, D = max(len(x) for x in ixs), len(next(iter(V[part[0]].values())))
        x = np.zeros((len(part), km, D), np.float32); pos = np.zeros((len(part), km, NPOS), np.float32); cm = np.zeros((len(part), km), bool)
        for r, di in enumerate(part):
            for j, i in enumerate(ixs[r]):
                x[r, j] = V[di][i]; pos[r, j] = docs[di].pos[i]; cm[r, j] = True
        t = lambda a: torch.from_numpy(a).to(dev)
        out = model.head(t(x), t(pos), t(cm), att=att)
        lg = out[0] if att else out
        lg_all[s:s + len(part)] = lg.float().cpu().numpy()
        if att:
            a = out[1].cpu().numpy()
            for r, di in enumerate(part):
                m = len(ixs[r])
                for j in range(m):
                    att_acc.setdefault(m - 1 - j, []).append(float(a[r, j]))
    return lg_all, {k: float(np.mean(v)) for k, v in att_acc.items()} if att else None


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def metrics(y, p, thr=0.5):
    y = np.asarray(y); pr = (np.asarray(p) >= thr).astype(int)
    cm = np.zeros((2, 2), int); np.add.at(cm, (y, pr), 1)
    tp = np.diag(cm).astype(float); P = tp / np.maximum(cm.sum(0), 1); R = tp / np.maximum(cm.sum(1), 1)
    F = 2 * P * R / np.maximum(P + R, 1e-12)
    return dict(macro_f1=float(F.mean()), macro_p=float(P.mean()), macro_r=float(R.mean()), acc=float(tp.sum() / cm.sum()), f1=F.tolist(), p=P.tolist(), r=R.tolist(), cm=cm.tolist(), thr=float(thr))


def best_threshold(y, p, lo=0.05, hi=0.95, step=0.005, smooth=4):
    ts = np.arange(lo, hi + 1e-9, step)
    f = np.array([metrics(y, p, t)["macro_f1"] for t in ts])
    k = np.convolve(np.pad(f, smooth, mode="edge"), np.ones(2 * smooth + 1) / (2 * smooth + 1), mode="valid")
    return float(ts[int(k.argmax())])


class EMA:
    def __init__(self, params, decay):
        self.p, self.d, self.n = params, decay, 0
        self.e = [p.detach().clone().float() for p in params]
        self.bak = None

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
        self.bak = None


def hms(s):
    s = int(max(0, s)); return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def tstate(model, params):
    ids = {id(p) for p in params}
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if id(p) in ids}


def load_tstate(model, st):
    sd = dict(model.named_parameters())
    for n, v in st.items():
        sd[n].data.copy_(v.to(sd[n].dtype))


def lr_factor(step, warm, total):
    return (step + 1) / warm if step < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))))


def train(model, tr, dev_docs, cfg, groups, unfreeze, unfreeze_fn, dev, pad, name, work, log=print):
    use_amp = dev == "cuda"
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=cfg["wd"])
    base = [g["lr"] for g in groups]
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg.get("init_scale", 4096.0), enabled=use_amp)
    ema = EMA(params, cfg["ema"])
    ys = np.array([d.y for d in tr]); n1 = max(1, int(ys.sum())); n0 = max(1, len(ys) - n1)
    cw = torch.tensor([(len(ys) / (2 * n0)) ** cfg["class_power"], (len(ys) / (2 * n1)) ** cfg["class_power"]], device=dev)
    log(f"train docs {len(tr)} (positive {n1}, negative {n0}), class weights {cw.tolist()}")
    if torch.cuda.device_count() > 1:
        object.__setattr__(model, "dp", nn.DataParallel(model.enc))
    bsz, E = cfg["batch_docs"], cfg["epochs"]
    spe = math.ceil(len(tr) / bsz)
    total = spe * E
    warm = max(1, int(cfg["warmup"] * total))
    ev_every = max(1, total // cfg["evals"])
    mb = cfg["mb"]
    ck = os.path.join(work, f"{name}.resume.pt")
    cand = [ck] + glob.glob(f"/kaggle/input/**/{name}.resume.pt", recursive=True) + glob.glob(f"/kaggle/input/**/{name}.resume.pt/**/*", recursive=True)
    cand = [c for c in cand if os.path.isfile(c)]
    step, best, best_state, hist, cal_done, used = 0, -1.0, None, [], False, 0.0
    if cand:
        try:
            c = torch.load(cand[0], map_location="cpu", weights_only=False)
            if cfg.get("rescue"):
                best_state, best, step, hist = c["best_state"], c["best"], c["step"], c["hist"]
                raise StopIteration
            load_tstate(model, c["state"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
            for e, s in zip(ema.e, c["ema"]):
                e.copy_(s)
            ema.n = c["ema_n"]; step, best, best_state, hist, total, cal_done = c["step"], c["best"], c["best_state"], c["hist"], c["total"], c["cal"]
            used = c.get("used", 0.0)
            log(f"resumed at step {step}/{total}")
        except StopIteration:
            pass
        except Exception as e:
            log(f"resume failed: {str(e)[:100]}")
            step, best, best_state, hist, cal_done, used = 0, -1.0, None, [], False, 0.0
    ev_every = max(1, total // cfg["evals"])
    if cfg.get("rescue"):
        assert cand and best_state is not None, "rescue: no resume checkpoint with a best state found"
        log(f"rescue: using the best weights (dev {best:.4f}) stored in the checkpoint at step {step}")
        return best_state, best_state, hist, params
    cur_k = -1
    recent, nskip = [], 0
    ev_docs = dev_docs
    if cfg.get("eval_docs") and len(dev_docs) > cfg["eval_docs"]:
        ev_docs = [dev_docs[i] for i in sorted(np.random.default_rng(0).choice(len(dev_docs), cfg["eval_docs"], replace=False))]
    t_sess, step0, t_save, t_ev = time.time(), step, time.time(), 0.0
    stage_t, stage_s, stage_ev, cal_k = t_sess, step0, 0.0, -2
    max_s = cfg["max_hours"] * 3600
    sess_s = cfg.get("session_hours", cfg["max_hours"]) * 3600
    def apply_unfreeze():
        nonlocal cur_k, stage_t, stage_s, stage_ev
        if not unfreeze:
            return
        frac = step / max(1, total)
        k = [kk for f, kk in unfreeze if frac >= f][-1]
        if k != cur_k:
            unfreeze_fn(k); cur_k = k; stage_t, stage_s, stage_ev = time.time(), step, t_ev; log(f"  unfrozen top {k} blocks at step {step}")
    pstd = 0.0
    lr_mult, rollbacks, bad_evals, gn_sum, gn_n, loss_sum, loss_n = 1.0, 0, 0, 0.0, 0, 0.0, 0
    name_of = {id(p): n for n, p in model.named_parameters()}
    def rollback():
        nonlocal lr_mult, rollbacks, stage_s
        load_tstate(model, best_state)
        for p, e in zip(params, ema.e):
            e.copy_(best_state[name_of[id(p)]].float())
        opt.state.clear(); scaler.update(4096.0 if use_amp else 1.0)
        lr_mult *= cfg.get("rb_decay", 0.5); rollbacks += 1; stage_s = step
        log(f"  rolled back to the best weights (dev {best:.4f}); learning rates now x{lr_mult:g} (rollback {rollbacks})")
    def quick_eval():
        nonlocal t_ev, pstd
        t = time.time()
        ema.swap_in()
        try:
            V = encode_vectors(model, ev_docs, dev, pad, lambda m: list(range(max(0, m - cfg["eval_ch"]), m)), cfg["cb"])
            lg, _ = head_probs(model, ev_docs, V, dev, lambda m: list(range(m)))
            p = sigmoid(lg); y = [d.y for d in ev_docs]
            f = metrics(y, p, best_threshold(y, p))["macro_f1"]; f5 = metrics(y, p, 0.5)["macro_f1"]
            st = tstate(model, params); pstd = float(np.std(p))
        finally:
            ema.restore()
        t_ev += time.time() - t
        return f, f5, st
    model.train()
    while step < total:
        ep = step // spe
        perm = np.random.default_rng(cfg["seed"] * 100003 + ep).permutation(len(tr))
        s_in = step - ep * spe
        bar = None
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=total, initial=step, desc="train", mininterval=60, dynamic_ncols=True)
        except Exception:
            pass
        for bi in range(s_in, spe):
            if step >= total:
                break
            apply_unfreeze()
            lr_f = (lr_factor(step, warm, total) * min(1.0, 0.05 + (step - stage_s + 1) / cfg.get("ramp_steps", 1)) if step > warm else lr_factor(step, warm, total)) * lr_mult
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * lr_f
            rng = np.random.default_rng((cfg["seed"] * 100003 + ep) * 7919 + bi)
            items, soft = [], []
            for di in perm[bi * bsz:(bi + 1) * bsz]:
                d = tr[di]; m = len(d.segs)
                k = int(rng.integers(cfg["k_lo"], cfg["k_hi"] + 1))
                if m <= k:
                    ix = list(range(m))
                else:
                    lk = min(cfg["last_k"], k)
                    ix = sorted(set(range(m - lk, m)) | set(rng.choice(m - lk, k - lk, replace=False).tolist()))
                items.append((d, ix)); soft.append(np.nan if d.soft is None else d.soft)
            y_all = torch.tensor([d.y for d, _ in items], dtype=torch.float32, device=dev)
            w_all = cw[y_all.long()]; wtot = w_all.sum()
            soft_all = torch.tensor(soft, dtype=torch.float32, device=dev)
            while True:
                try:
                    run = 0.0
                    for s in range(0, len(items), mb):
                        b = collate(items[s:s + mb], pad, dev, cfg["tok_mask"], rng)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            lg = model(b).float()
                        y, w, zt = y_all[s:s + mb], w_all[s:s + mb], soft_all[s:s + mb]
                        t = y * (1 - cfg["label_smooth"]) + 0.5 * cfg["label_smooth"]
                        ce = F.binary_cross_entropy_with_logits(lg, t, reduction="none")
                        if cfg["kd_alpha"] > 0:
                            has = ~torch.isnan(zt)
                            T = cfg["kd_T"]
                            kd = F.binary_cross_entropy_with_logits(lg / T, torch.sigmoid(torch.nan_to_num(zt) / T), reduction="none") * T * T
                            a = cfg["kd_alpha"] * has.float()
                            ce = (1 - a) * ce + a * kd
                        loss = (w * ce).sum() / wtot
                        scaler.scale(loss).backward(); run += float(loss.detach())
                    break
                except RuntimeError as e:
                    if is_oom(e) and mb > 1:
                        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); mb = max(1, mb // 2); log(f"  out of memory -> {mb} documents per micro-batch")
                        continue
                    raise
            scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], cfg["clip"]))
            if math.isfinite(gn):
                gn_sum += gn; gn_n += 1
            loss_sum += run; loss_n += 1
            sc0 = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); ema.update(); step += 1
            skipped = scaler.get_scale() < sc0
            nskip += skipped; recent = (recent + [skipped])[-100:]
            if step == cfg["sanity_step"] and np.mean(recent) > 0.4:
                raise RuntimeError(f"{int(np.sum(recent))} of the last {len(recent)} optimizer steps were skipped (inf/NaN gradients, loss scale {scaler.get_scale():g}): training is not updating the weights")
            if bar is not None:
                bar.update(1)
                if step % 50 == 0:
                    bar.set_postfix(loss=f"{run:.3f}")
            if step % 50 == 0 and bar is None:
                log(f"  step {step}/{total} loss {run:.3f}")
            el = used + time.time() - T0
            if cal_k != cur_k and step - stage_s >= cfg["cal_steps"]:
                cal_k = cur_k; cal_done = True
                sps = (time.time() - stage_t - (t_ev - stage_ev)) / (step - stage_s)
                allow = (cfg["train_frac"] * max_s - el) / (sps * 1.1)
                if step + allow < total:
                    total = max(warm + 50, int(step + allow)); ev_every = max(1, total // cfg["evals"])
                    log(f"  time budget: {sps:.2f}s/step -> total steps reduced to {total}")
                else:
                    log(f"  {sps:.2f}s/step, projected training time {hms((total - step) * sps * 1.1)}")
            stop = el > cfg["stop_frac"] * max_s
            pause = (time.time() - T0 > 0.93 * sess_s) and step < total and not stop
            if step % ev_every == 0 or step >= total or stop:
                model.eval(); f, f5, st = quick_eval(); model.train()
                if f > best:
                    best, best_state = f, st
                tl, gnm = loss_sum / max(1, loss_n), gn_sum / max(1, gn_n); loss_sum, loss_n, gn_sum, gn_n = 0.0, 0, 0.0, 0
                hist.append(dict(step=step, epoch=step / spe, dev_macro_f1_tuned=f, dev_macro_f1_0_5=f5, loss=tl, grad_norm=gnm, lr_mult=lr_mult, skipped_steps=int(nskip), loss_scale=float(scaler.get_scale()), dev_prob_std=pstd))
                left = (total - step) * (time.time() - t_sess - t_ev) / max(1, step - step0)
                log(f"  step {step}/{total} (epoch {step / spe:.2f}) dev macro-F1 tuned {f:.4f} @0.5 {f5:.4f} best {best:.4f} | train loss {tl:.4f} grad norm {gnm:.2f} lr x{lr_mult:g} | prob std {pstd:.3f} skipped {int(nskip)} scale {scaler.get_scale():g} | ETA {hms(left)}")
                bad = (pstd < 0.02 and f < 0.4) or (best > 0 and f < best - cfg.get("drop_tol", 0.05))
                bad_evals = bad_evals + 1 if bad else 0
                if bad and best_state is not None and step < total:
                    if rollbacks < cfg.get("max_rollbacks", 3):
                        rollback()
                    else:
                        log("  dev score keeps falling after repeated rollbacks: stopping and keeping the best weights")
                        total = step
                elif cfg.get("patience") and f <= best and len(hist) >= cfg["patience"] and max(h["dev_macro_f1_tuned"] for h in hist[-cfg["patience"]:]) <= best - 1e-9 and step > 0.6 * total:
                    log("  no dev improvement for several evaluations: stopping"); total = step
            if (time.time() - t_save > cfg["save_every"] and step < total) or (stop and step < total) or pause:
                torch.save(dict(state=tstate(model, params), opt=opt.state_dict(), scaler=scaler.state_dict(), ema=[e.cpu() for e in ema.e], ema_n=ema.n,
                                step=step, best=best, best_state=best_state, hist=hist, total=total, cal=cal_done, used=el), ck + ".tmp")
                os.replace(ck + ".tmp", ck); t_save = time.time()
            if pause:
                raise Paused(f"session time is nearly over: progress saved at step {step}/{total}. Start this notebook again with this run's output attached as an input to continue")
            if stop:
                log("  time limit reached: stopping training"); total = step
                break
        if bar is not None:
            bar.close()
    ema.swap_in()
    last_state = tstate(model, params)
    ema.restore()
    if best_state is None:
        best_state = last_state
    if os.path.exists(ck):
        os.remove(ck)
    return best_state, last_state, hist, params


class _LMLoss(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, ids, tgt):
        lg = self.m(ids)[0].float()
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100).view(1)


def lm_adapt(bb, docs, dev_docs, cfg, dev, pad, work, log=print):

    fin = os.path.join(work, "lm_adapt.pt"); part = fin + ".part"
    hit = [fin] + glob.glob("/kaggle/input/**/lm_adapt.pt", recursive=True)
    hit = [h for h in hit if os.path.isfile(h)]
    if hit:
        bb.model.load_state_dict(torch.load(hit[0], map_location="cpu")); log(f"LM adaptation: loaded {hit[0]}"); return
    m, L, B, acc = bb.model, cfg["W"], cfg.get("lm_mb", 8), cfg.get("lm_acc", 4)
    for p in m.parameters():
        p.requires_grad_(True)
    m.to(dev).train()
    net = _LMLoss(m)
    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lm_lr"], betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    budget, used, step = cfg["lm_hours"] * 3600, 0.0, 0
    if os.path.isfile(part):
        c = torch.load(part, map_location="cpu", weights_only=False); m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); used, step = c["used"], c["step"]; log(f"LM adaptation resumed at step {step}")
    def batch(rng, pool):
        X = np.full((B, L), pad, np.int64); Y = np.full((B, L), -100, np.int64)
        for b in range(B):
            d = pool[int(rng.integers(len(pool)))]; t = d.tail.astype(np.int64)
            if len(t) < 32:
                t = np.concatenate([d.head.astype(np.int64), t])
            hi = len(t) - 1
            e = hi - int(rng.integers(0, max(1, min(hi - 32, 1500)))) if rng.random() < cfg.get('lm_end_frac', 0.6) else int(rng.integers(min(hi, 64), hi + 1))
            s = max(0, e - L); w = t[s:e + 1]
            X[b, :len(w) - 1] = w[:-1]; Y[b, :len(w) - 1] = w[1:]
        return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    def evalloss():
        m.eval(); r = np.random.default_rng(1); ls = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            for _ in range(12):
                x, y = batch(r, dev_docs); ls.append(float(net(x, y).mean()))
        m.train(); return float(np.mean(ls))
    log(f"LM adaptation: {cfg['lm_hours']}h budget, held-out end-of-document LM loss before: {evalloss():.4f}" if not step else "")
    t0, t_save, run = time.time(), time.time(), []
    rng = np.random.default_rng(1000 + step)
    while used + time.time() - t0 < budget:
        el = used + time.time() - t0; fr = el / budget
        lr = cfg["lm_lr"] * (min(1.0, (step + 1) / 100) * max(0.05, 0.5 * (1 + math.cos(math.pi * fr))))
        for g in opt.param_groups:
            g["lr"] = lr
        try:
            for _ in range(acc):
                x, y = batch(rng, docs)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    loss = net(x, y).mean()
                scaler.scale(loss / acc).backward(); run.append(float(loss))
        except RuntimeError as e:
            if is_oom(e) and B > 1:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); B, acc = max(1, B // 2), acc * 2; log(f"  LM: out of memory -> micro-batch {B} x {acc}"); continue
            raise
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if step % 100 == 0:
            log(f"  LM step {step} loss {np.mean(run[-100 * acc:]):.4f} lr {lr:.2e} elapsed {hms(el)}")
        if time.time() - t_save > 1800:
            torch.save(dict(m=m.state_dict(), o=opt.state_dict(), used=used + time.time() - t0, step=step), part + ".tmp"); os.replace(part + ".tmp", part); t_save = time.time()
    log(f"LM adaptation done in {step} steps; held-out end-of-document LM loss after: {evalloss():.4f}")
    torch.save(m.state_dict(), fin)
    if os.path.isfile(part):
        os.remove(part)
    m.cpu(); del opt, net; torch.cuda.empty_cache()


def teacher_logits(model, docs, dev, pad, ch, cb, path, log=print):
    done = {}
    if os.path.exists(path):
        done = json.load(open(path))
    todo = [i for i in range(len(docs)) if str(i) not in done]
    for s in range(0, len(todo), 1500):
        idx = todo[s:s + 1500]; part = [docs[i] for i in idx]
        V = encode_vectors(model, part, dev, pad, lambda m: list(range(max(0, m - ch), m)), cb)
        lg, _ = head_probs(model, part, V, dev, lambda m: list(range(m)))
        done.update({str(i): float(z) for i, z in zip(idx, lg)})
        json.dump(done, open(path, "w")); log(f"  teacher logits {len(done)}/{len(docs)}")
    return done


def write_zip(path, preds):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(preds))
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["prediction.json"]


def make_preds(ids, p, thr):
    assert len(ids) == len(set(map(str, ids))) == len(p)
    return [{"id": i, "pred": int(x >= thr)} for i, x in zip(ids, p)]


def main(name, A, ckpt, tokf, build, cfg, out, work, teacher_dir=None, log=print):
    os.makedirs(out, exist_ok=True); os.makedirs(work, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    paths = ensure_data()
    raw = {k: load_docs(paths[k + ".json"]) for k in ("train", "dev", "test")}
    if cfg.get("smoke"):
        raw = {k: v[:cfg["smoke"]] for k, v in raw.items()}
    assert all(r["y"] in (0, 1) for r in raw["train"] + raw["dev"]), "labels must be 0/1"
    th = lambda r: hashlib.md5(" ".join(str(r["text"]).split()).encode()).hexdigest()
    tid, tx = {str(r["id"]) for r in raw["test"]}, {th(r) for r in raw["test"]}
    dtx = {th(r) for r in raw["dev"]}
    log(f"overlap with test: dev by id {sum(str(r['id']) in tid for r in raw['dev'])}, dev by text {sum(th(r) in tx for r in raw['dev'])}, train by id {sum(str(r['id']) in tid for r in raw['train'])}, train by text {sum(th(r) in tx for r in raw['train'])}, train-dev text {sum(th(r) in dtx for r in raw['train'])}")
    keep = [r for r in raw["dev"] if str(r["id"]) not in tid and th(r) not in tx]
    if len(keep) != len(raw["dev"]):
        log(f"removed {len(raw['dev']) - len(keep)} dev documents that are also test cases; {len(keep)} left")
        raw["dev"] = keep
    log({k: len(v) for k, v in raw.items()}, "positive share train", np.mean([r["y"] for r in raw["train"]]), "dev", np.mean([r["y"] for r in raw["dev"]]))
    tok = A.load_tokenizer(tokf); pad = tok.pad_id
    docs = {k: tokenize_docs(raw[k], tok, cfg, os.path.join(work, f"{name}_{k}")) for k in raw}
    bb, groups_fn, uf = build()
    if cfg.get("lm_hours"):
        lm_adapt(bb, docs["train"], docs["dev"], cfg, dev, pad, work, log)
    model = DocModel(bb, cfg).to(dev)
    groups = groups_fn(model)
    sched, ufn = uf if uf else (None, None)
    ntr = sum(p.numel() for g in groups for p in g["params"])
    nall = sum(p.numel() for p in model.parameters())
    log(f"{name}: trainable parameters {ntr:,} of {nall:,}")
    if teacher_dir:
        fs = glob.glob(os.path.join(teacher_dir, "**", "*_train_logits.json"), recursive=True)
        if not fs:
            for z in glob.glob(os.path.join(teacher_dir, "**", "*_ALL_outputs.zip"), recursive=True):
                zipfile.ZipFile(z).extractall(os.path.join(work, "teacher")); fs = glob.glob(os.path.join(work, "teacher", "**", "*_train_logits.json"), recursive=True)
        assert fs, "teacher logits not found"
        tl = json.load(open(fs[0])); hit = 0; log(f"teacher file {fs[0]} ({len(fs)} found)")
        for i, d in enumerate(docs["train"]):
            if str(i) in tl:
                d.soft = tl[str(i)]; hit += 1
        log(f"teacher logits for {hit}/{len(docs['train'])} training documents")
    t_train = time.time()
    try:
        best_state, last_state, hist, params = train(model, docs["train"], docs["dev"], cfg, groups, sched, ufn, dev, pad, name, work, log)
    except Paused as e:
        log(str(e))
        return None
    train_secs = time.time() - t_train
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
    summary = dict(name=name, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}, trainable_params=ntr, total_params=nall,
                   backbone_params=int(bb.n_params), model_mb_fp32=nall * 4 / 2**20, peak_gpu_gb=peak, train_seconds=train_secs, history=hist, kinds={})
    torch.save(best_state, os.path.join(out, f"{name}_best_trainable.pt")); torch.save(last_state, os.path.join(out, f"{name}_last_trainable.pt"))
    ydev = np.array([d.y for d in docs["dev"]])
    probs = {}
    inf_t = {}
    for kind, st in (("best", best_state), ("last", last_state)):
        load_tstate(model, st)
        t = time.time()
        Vd = encode_vectors(model, docs["dev"], dev, pad, lambda m: list(range(m)), cfg["cb"])
        inf_t[kind] = (time.time() - t) / len(docs["dev"])
        Vt = encode_vectors(model, docs["test"], dev, pad, lambda m: list(range(m)), cfg["cb"])
        table = {}
        for mname in sel_modes(10):
            lg, _ = head_probs(model, docs["dev"], Vd, dev, lambda m, mname=mname: sel_modes(m)[mname])
            p = sigmoid(lg); thr = best_threshold(ydev, p)
            table[mname] = dict(tuned=metrics(ydev, p, thr), at_0_5=metrics(ydev, p, 0.5))
        _, att = head_probs(model, docs["dev"], Vd, dev, lambda m: list(range(m)), att=True)
        LD, LT_ = {}, {}
        for mname in ("all", "last8", "last4"):
            f = lambda m, mname=mname: sel_modes(m)[mname]
            LD[mname], _ = head_probs(model, docs["dev"], Vd, dev, f); LT_[mname], _ = head_probs(model, docs["test"], Vt, dev, f)
        LD["tta"], LT_["tta"] = np.mean([LD[k] for k in ("all", "last8", "last4")], 0), np.mean([LT_[k] for k in ("all", "last8", "last4")], 0)
        score = {m: metrics(ydev, sigmoid(LD[m]), best_threshold(ydev, sigmoid(LD[m])))["macro_f1"] for m in LD}
        pick = max(score, key=score.get)
        pd_, pt_ = LD[pick], LT_[pick]
        table["tta"] = dict(tuned=metrics(ydev, sigmoid(LD["tta"]), best_threshold(ydev, sigmoid(LD["tta"]))), at_0_5=metrics(ydev, sigmoid(LD["tta"]), 0.5))
        probs[kind] = (sigmoid(pd_), sigmoid(pt_), pick)
        summary["kinds"][kind] = dict(chosen_mode=pick, section_ablation=table, attention_by_chunks_from_end=att)
        log(f"[{kind}] chosen mode {pick}: dev macro-F1 tuned {table[pick]['tuned']['macro_f1']:.4f} @0.5 {table[pick]['at_0_5']['macro_f1']:.4f}")
        log("   section ablation (tuned macro-F1): " + "  ".join(f"{m} {v['tuned']['macro_f1']:.3f}" for m, v in table.items()))
    probs["avg"] = ((probs["best"][0] + probs["last"][0]) / 2, (probs["best"][1] + probs["last"][1]) / 2, "best+last")
    dev_ids, test_ids = [d.id for d in docs["dev"]], [d.id for d in docs["test"]]
    for kind, (pdv, ptt, pick) in probs.items():
        thr = best_threshold(ydev, pdv)
        m_t, m_5 = metrics(ydev, pdv, thr), metrics(ydev, pdv, 0.5)
        summary["kinds"].setdefault(kind, {}).update(threshold=thr, dev_tuned=m_t, dev_at_0_5=m_5, mode=pick)
        log(f"[{kind}] threshold {thr:.3f} dev macro-F1 {m_t['macro_f1']:.4f} (P {m_t['macro_p']:.3f} R {m_t['macro_r']:.3f}) | at 0.5: {m_5['macro_f1']:.4f}")
        np.savez_compressed(os.path.join(out, f"{name}_preds_{kind}.npz"), dev_ids=np.array(dev_ids, dtype=str), dev_p=pdv, dev_y=ydev, test_ids=np.array(test_ids, dtype=str), test_ids_json=np.array(json.dumps(test_ids)), test_p=ptt, thr=thr)
        write_zip(os.path.join(out, f"{name}_{kind}_submission.zip"), make_preds(test_ids, ptt, thr))
        if kind == "best":
            pred = (pdv >= thr).astype(int); lens = np.array([d.n for d in docs["dev"]])
            rows = ["id,y,prob,pred,tokens,chunks"] + [f"{d.id},{d.y},{p:.4f},{q},{d.n},{len(d.segs)}" for d, p, q in zip(docs["dev"], pdv, pred)]
            open(os.path.join(out, f"{name}_dev_predictions.csv"), "w").write("\n".join(rows))
            grp = {g: lens[(ydev == a) & (pred == b)] for g, (a, b) in dict(TP=(1, 1), TN=(0, 0), FP=(0, 1), FN=(1, 0)).items()}
            summary["error_analysis_tokens"] = {g: dict(n=int(len(v)), mean_tokens=float(v.mean()) if len(v) else 0.0, median_tokens=float(np.median(v)) if len(v) else 0.0) for g, v in grp.items()}
    summary["inference_seconds_per_doc"] = inf_t
    summary["gpu_count"] = torch.cuda.device_count()
    if cfg["dump_train"]:
        load_tstate(model, best_state)
        teacher_logits(model, docs["train"], dev, pad, cfg["dump_ch"], cfg["cb"], os.path.join(out, f"{name}_train_logits.json"), log)
    json.dump(summary, open(os.path.join(out, f"{name}_summary.json"), "w"), indent=1)
    for f in glob.glob(os.path.join(work, "*.pkl")):
        os.remove(f)
    zp = os.path.join(out, f"{name}_ALL_outputs.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(out, "*"))):
            if os.path.isfile(f) and not f.endswith("_ALL_outputs.zip") and "phase4_data" not in f:
                z.write(f, os.path.basename(f))
    log(zp, f"{os.path.getsize(zp) / 1e6:.1f} MB", "total time", hms(time.time() - T0))
    return summary


def default_groups(model, head_lr, peft_lr, wd=0.01):
    bbp = [p for p in model.enc.parameters() if p.requires_grad]
    g = [dict(params=list(model.head.parameters()), lr=head_lr, weight_decay=wd)]
    if bbp:
        g.append(dict(params=bbp, lr=peft_lr, weight_decay=wd))
    return g
