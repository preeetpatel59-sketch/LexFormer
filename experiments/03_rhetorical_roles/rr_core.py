"""Phase-3 Rhetorical-Role (RR) pipeline shared by the four notebooks.

TASK   Every sentence of a legal document gets exactly one of 13 rhetorical-role labels (domains: Corporate Law CL, Information Technology IT).
       Metric: Macro-F1 (plain mean of the per-label F1), so rare labels count as much as frequent ones.

MODEL  Phase-1 language model (decoder-only, causal)  ->  hidden state of every token
       -> one vector per sentence (mean of the sentence tokens + the state of the separator token that closes the sentence)
       -> [context mode] BiGRU over the sentence vectors of the window  (sentences left AND right of a sentence become visible)
       -> linear layer -> 13 logits.
CONTEXT MODES  "sentence": every sentence is encoded alone, no BiGRU (sentence-only baseline).
               "window":   consecutive sentences are packed into one token window (<= W tokens); the causal LM already shows each sentence
                           its left neighbours, the BiGRU adds the right neighbours.  Windows overlap by ~50 %; at test time the
                           probabilities of a sentence from all windows that contain it are averaged (centre windows weigh more).
DECISION SETTINGS are all in the notebook's settings cell (cfg dict); nothing here chooses epochs, learning rates, ranks etc.
"""
import os, re, json, glob, math, time, copy, random, zipfile
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "Exploration-Lab/CS-781-Capstone"
DATA_NAMES = ["CL_train.json", "CL_dev.json", "IT_train.json", "IT_dev.json", "label_vocab.json", "CL_test.json", "IT_test.json"]


# ============================================================================================ data
def find_file(name, roots=("/kaggle/input", "/kaggle/working", ".")):
    for r in roots:
        hits = [h for h in glob.glob(os.path.join(r, "**", name), recursive=True) if "__MACOSX" not in h]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def ensure_phase3_data(dest="/kaggle/working/phase3_data", repo=REPO):
    """Use the Phase-3 files if they are attached; otherwise download them (by file name) from the gated Hugging Face dataset.
    Needs Internet ON, the dataset terms accepted on the website and the token in the Kaggle secret HF_TOKEN (or env HF_TOKEN)."""
    if all(find_file(n) for n in DATA_NAMES):
        print("Phase-3 files found locally:", os.path.dirname(find_file("CL_train.json"))); return
    from huggingface_hub import HfApi, hf_hub_download, login
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        tok = os.environ.get("HF_TOKEN")
    if not tok:
        import getpass
        tok = getpass.getpass("Hugging Face token (read access, dataset terms accepted): ")
    login(token=tok)
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    os.makedirs(dest, exist_ok=True)
    for n in DATA_NAMES:
        if find_file(n, roots=(dest,)): continue
        c = [f for f in files if f == n or f.endswith("/" + n)]
        pref = [f for f in c if any(k in f.lower() for k in ("phase_3", "phase3", "_rr", "/rr"))]
        c = pref or c
        if not c: raise RuntimeError(f"{n} not found in {repo}. Files look like: {files[:15]}")
        if len(c) > 1: print(f"  note: {n} appears {len(c)} times {c[:4]}; using {sorted(c, key=len)[0]}")
        p = hf_hub_download(repo, sorted(c, key=len)[0], repo_type="dataset", local_dir=dest)
        print("  downloaded", n, "->", p)


def load_vocab(path):
    v = json.load(open(path, encoding="utf-8"))
    if isinstance(v, dict):
        v = [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])] if all(isinstance(x, int) for x in v.values()) else list(v.values())
    v = ["None" if x is None else str(x) for x in v]
    assert len(v) == len(set(v)), "label_vocab has duplicates"
    return v


def load_split(path, domain):
    """-> {"CL|doc_id": {"id", "domain", "sents": [str], "labels": [str] | None}}  (accepts a list of documents or a dict keyed by id)."""
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("text"), list) and not any(isinstance(v, dict) for v in raw.values()): items = [raw]
    elif isinstance(raw, dict): items = [({**v, "id": v.get("id", k)} if isinstance(v, dict) else {"id": k, "text": v}) for k, v in raw.items()]
    else: items = raw
    docs = {}
    for it in items:
        did = str(it["id"]); sents = [str(s) for s in it["text"]]; labs = it.get("labels")
        if labs is not None:
            labs = ["None" if l is None else str(l) for l in labs]
            assert len(labs) == len(sents), f"{path} doc {did}: {len(labs)} labels for {len(sents)} sentences"
        docs[f"{domain}|{did}"] = dict(id=did, domain=domain, sents=sents, labels=labs)
    return docs


def load_all(labels=None):
    """-> dict(labels, train, dev, test) of raw documents (train/dev/test merge CL and IT; the key carries the domain)."""
    vocab = load_vocab(find_file("label_vocab.json"))
    out = dict(labels=vocab)
    for part in ("train", "dev", "test"):
        d = {}
        for dom in ("CL", "IT"):
            p = find_file(f"{dom}_{part}.json"); assert p, f"{dom}_{part}.json not found"
            d.update(load_split(p, dom))
        out[part] = d
    for part in ("train", "dev"):
        for k, v in out[part].items():
            bad = [l for l in v["labels"] if l not in vocab]
            assert not bad, f"{k}: label(s) {sorted(set(bad))[:4]} not in label_vocab.json {vocab}"
    return out


class Enc:
    __slots__ = ("key", "id", "domain", "ids", "y", "soft")

    def __init__(self, key, did, domain, ids, y=None, soft=None):
        self.key, self.id, self.domain, self.ids, self.y, self.soft = key, did, domain, ids, y, soft


def encode_docs(docs, tok, label2i, max_sent_tok):
    """Each sentence -> token ids (cut at max_sent_tok) + one separator token (the tokenizer's EOS id)."""
    sep, out = tok.eos_id, {}
    for k, d in docs.items():
        ids = []
        for s in d["sents"]:
            t = list(tok.encode(s))[:max_sent_tok] or [sep]
            ids.append(t + [sep])
        y = np.array([label2i[l] for l in d["labels"]], dtype=np.int64) if d["labels"] is not None else None
        out[k] = Enc(k, d["id"], d["domain"], ids, y)
    return out


def with_soft(encs, soft_by_key, keep_gold=False):
    """Copy of the Enc objects that have a teacher distribution; gold labels are dropped unless keep_gold (transfer set)."""
    out = {}
    for k, e in encs.items():
        if k not in soft_by_key: continue
        s = soft_by_key[k]; assert len(s) == len(e.ids), f"teacher probabilities for {k}: {len(s)} rows for {len(e.ids)} sentences"
        out[k] = Enc(e.key, e.id, e.domain, e.ids, e.y if keep_gold else None, s.astype(np.float32))
    return out


# ============================================================================================ windows / batches
def windows(enc, W, ctx, rng=None, step_frac=0.5):
    """List of (i, j): sentences i..j-1 packed into one window of <= W tokens (a single over-long sentence is its own window)."""
    n = len(enc.ids)
    if ctx == "sentence": return [(i, i + 1) for i in range(n)]
    L = [len(s) for s in enc.ids]; out, i = [], 0
    while i < n:
        j, tot = i, 0
        while j < n and (tot + L[j] <= W or j == i): tot += L[j]; j += 1
        out.append((i, j))
        if j >= n: break
        i += max(1, int((j - i) * (step_frac if rng is None else rng.uniform(0.4, 0.7))))
    return out


def _tok_len(it):
    e, i, j = it
    return sum(len(e.ids[k]) for k in range(i, j))


def make_batch(items, pad_id, n_labels, device, tok_mask=0.0, rng=None):
    B = len(items); S = max(j - i for _, i, j in items); T = max(_tok_len(it) for it in items)
    ids = np.full((B, T), pad_id, np.int64); st = np.zeros((B, S), np.int64); en = np.zeros((B, S), np.int64)
    sm = np.zeros((B, S), bool); y = np.full((B, S), -100, np.int64)
    soft = np.zeros((B, S, n_labels), np.float32) if any(e.soft is not None for e, _, _ in items) else None
    ex = np.zeros((B, S, 4), np.float32)          # where the sentence sits in its document + domain (only used when the model has n_extra = 4)
    for b, (e, i, j) in enumerate(items):
        pos = 0
        for s, k in enumerate(range(i, j)):
            t = e.ids[k]; ids[b, pos:pos + len(t)] = t
            st[b, s], en[b, s], sm[b, s] = pos, pos + len(t) - 1, True        # tokens [st, en) = sentence, token en = separator
            pos += len(t)
            n = len(e.ids); ex[b, s] = (k / max(1, n - 1), float(e.domain == "IT"), math.log1p(k) / 8.0, math.log1p(n - 1 - k) / 8.0)
            if e.y is not None: y[b, s] = e.y[k]
            if soft is not None and e.soft is not None: soft[b, s] = e.soft[k]
    if tok_mask > 0 and rng is not None:          # training-time augmentation: blank out a few word tokens (never the separators); labels are untouched
        sepm = np.zeros(ids.shape, bool)
        for b in range(B): sepm[b, en[b][sm[b]]] = True
        drop = (rng.random(ids.shape) < tok_mask) & ~sepm & (ids != pad_id)
        ids = np.where(drop, pad_id, ids)
    out = dict(ids=torch.from_numpy(ids), st=torch.from_numpy(st), en=torch.from_numpy(en), sm=torch.from_numpy(sm), y=torch.from_numpy(y), ex=torch.from_numpy(ex))
    if soft is not None: out["soft"] = torch.from_numpy(soft)
    return {k: v.to(device) for k, v in out.items()}


def train_batches(encs, cfg, epoch_seed, rare_set=None):
    """All windows of one epoch, grouped into micro-batches of similar token length (less padding), batch order shuffled."""
    rng = random.Random(epoch_seed); items = []
    for e in encs.values():
        for (i, j) in windows(e, cfg["W"], cfg["ctx"], rng):
            items.append((e, i, j))
            if rare_set and cfg.get("rare_dup", 1) > 1 and e.y is not None and any(int(l) in rare_set for l in e.y[i:j]):
                items += [(e, i, j)] * (cfg["rare_dup"] - 1)
    rng.shuffle(items)
    bs, batches = cfg["bs"], []
    for g in range(0, len(items), bs * 50):
        grp = sorted(items[g:g + bs * 50], key=_tok_len)
        batches += [grp[k:k + bs] for k in range(0, len(grp), bs)]
    rng.shuffle(batches)
    return batches


# ============================================================================================ model
class RRModel(nn.Module):
    """backbone token states -> sentence vectors -> (BiGRU over the window) -> label logits."""

    def __init__(self, bb, n_labels, ctx="window", gru_hidden=256, dropout=0.2, pool="meanlast", n_extra=0):
        super().__init__()
        self.bb_model, self.bb, self.pool, self.use_gru = bb.model, bb, pool, (ctx != "sentence")
        d = bb.d_model; din = 2 * d if pool == "meanlast" else d
        self.drop, self.n_extra = nn.Dropout(dropout), n_extra
        pe = 0
        if n_extra:      # position of the sentence in the document (+ domain): the window alone cannot tell the beginning of a judgment from its end
            self.pos = nn.Sequential(nn.Linear(n_extra, 32), nn.GELU()); pe = 32
        if self.use_gru:
            self.gru = nn.GRU(din + pe, gru_hidden, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * gru_hidden + pe, n_labels)
        else:
            self.mlp = nn.Sequential(nn.Linear(din + pe, gru_hidden), nn.GELU(), nn.Dropout(dropout)); self.out = nn.Linear(gru_hidden, n_labels)

    def forward(self, ids, st, en, sm, ex=None):
        shim = copy.copy(self.bb); shim.model = self.bb_model          # DataParallel replicates bb_model, not the plain Backbone object
        h = shim.hidden(ids).float()                                  # [B,T,d]
        d = h.size(-1)
        cs = F.pad(h.cumsum(1), (0, 0, 1, 0))                         # cs[t] = sum of h[:t]
        gat = lambda idx: torch.gather(cs, 1, idx.unsqueeze(-1).expand(-1, -1, d))
        mean = (gat(en) - gat(st)) / (en - st).clamp(min=1).unsqueeze(-1).float()
        last = torch.gather(h, 1, en.unsqueeze(-1).expand(-1, -1, d))
        x = mean if self.pool == "mean" else last if self.pool == "last" else torch.cat([mean, last], -1)
        x = self.drop(x)
        pe = self.pos(ex.float()) if self.n_extra else None
        if pe is not None: x = torch.cat([x, pe], -1)
        if self.use_gru:
            lens = sm.sum(1).clamp(min=1).cpu()
            y, _ = self.gru(nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False))
            x, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=sm.size(1))
            x = self.drop(x)
            return self.out(torch.cat([x, pe], -1) if pe is not None else x)
        return self.out(self.mlp(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())


def make_groups(model, head_lr, peft_lr, wd=0.01):
    """Two learning-rate groups: the new head and every other trainable tensor (adapter matrices, or unfrozen backbone weights)."""
    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bb_model.")]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bb_model.")]
    g = [dict(params=head, lr=head_lr, weight_decay=wd)]
    if rest: g.append(dict(params=rest, lr=peft_lr, weight_decay=wd))
    return g


# ============================================================================================ scoring
def scores(gold, pred, n_labels):
    """gold/pred: integer arrays. Macro-F1 averaged over the labels that occur in gold or predictions (scikit-learn's default);
    macro_f1_all13 averages over all labels (absent ones count 0)."""
    cm = np.zeros((n_labels, n_labels), np.int64); np.add.at(cm, (gold, pred), 1)
    tp = np.diag(cm).astype(float); sup, pc = cm.sum(1), cm.sum(0)
    P = np.divide(tp, pc, out=np.zeros(n_labels), where=pc > 0); R = np.divide(tp, sup, out=np.zeros(n_labels), where=sup > 0)
    F1 = np.divide(2 * P * R, P + R, out=np.zeros(n_labels), where=(P + R) > 0)
    pres = (sup > 0) | (pc > 0)
    return dict(macro_f1=float(F1[pres].mean()), macro_p=float(P[pres].mean()), macro_r=float(R[pres].mean()), macro_f1_all13=float(F1.mean()),
                per_label=dict(P=P.tolist(), R=R.tolist(), F1=F1.tolist(), support=sup.tolist()), confusion=cm.tolist())


def adjust(probs, prior, tau, banned=()):
    """Logit adjustment: divide the probabilities by prior**tau (tau 0 = unchanged); labels in `banned` are never predicted."""
    p = probs if tau == 0 else probs / np.power(prior[None, :], tau)
    if len(banned): p = p.copy(); p[:, list(banned)] = 0.0
    return p / np.maximum(p.sum(1, keepdims=True), 1e-12)


def transitions(encs, n):
    """log P(label_t | label_t-1) from the gold label sequences of the training documents (add-one smoothed)."""
    T = np.ones((n, n))
    for e in encs.values():
        if e.y is not None and len(e.y) > 1: np.add.at(T, (e.y[:-1], e.y[1:]), 1)
    return np.log(T / T.sum(1, keepdims=True))


def viterbi(logp, logT, lam):
    """Best label sequence for  sum_t logp[t, y_t] + lam * sum_t logT[y_t-1, y_t]  (lam 0 = plain argmax per sentence)."""
    n, K = logp.shape
    if not lam or n < 2: return logp.argmax(1)
    dp, bp = logp[0].copy(), np.zeros((n, K), np.int64)
    for t in range(1, n):
        cand = dp[:, None] + lam * logT; bp[t] = cand.argmax(0); dp = cand.max(0) + logp[t]
    y = np.zeros(n, np.int64); y[-1] = int(dp.argmax())
    for t in range(n - 1, 0, -1): y[t - 1] = bp[t, y[t]]
    return y


def decode(p, prior, tau, logT=None, lam=0.0, banned=()):
    q = adjust(p, prior, tau, banned)
    return q.argmax(1) if not lam else viterbi(np.log(q + 1e-9), logT, lam)


def score_split(encs, probs, n_labels, prior=None, tau=0.0, by_domain=True, logT=None, lam=0.0, banned=()):
    def run(keys):
        g = np.concatenate([encs[k].y for k in keys]); p = np.concatenate([decode(probs[k], prior, tau, logT, lam, banned) for k in keys]); return scores(g, p, n_labels)
    keys = [k for k in encs if encs[k].y is not None and k in probs]
    out = {"all": run(keys)}
    if by_domain:
        for dom in sorted({encs[k].domain for k in keys}):
            ks = [k for k in keys if encs[k].domain == dom]
            if ks: out[dom] = run(ks)
    return out


def label_counts(encs, n_labels):
    c = np.zeros(n_labels)
    for e in encs.values():
        if e.y is not None: c += np.bincount(e.y[e.y >= 0], minlength=n_labels)
    return c


def class_weights(encs, n_labels, power=0.5, cap=4.0, min_count=50):
    """Inverse-frequency^power weights. Labels with fewer than min_count training sentences are weighed as if they had min_count:
    otherwise a label with 3 examples gets the largest weight and the model over-predicts it (seen in the first GraphProp / CapsuleRoute runs)."""
    c = np.maximum(label_counts(encs, n_labels), max(1, min_count)); w = (c.sum() / (n_labels * c)) ** power
    return torch.tensor(np.minimum(w / w.mean(), cap), dtype=torch.float32), c / c.sum()


# ============================================================================================ inference
def _is_oom(e): return "out of memory" in str(e).lower()


@torch.no_grad()
def predict_probs(model, encs, cfg, device, n_labels, pad_id, bs=None):
    """{key: [n_sentences, n_labels] probabilities}; sentences covered by several windows get a centre-weighted average."""
    model.eval(); bs = bs or cfg["bs"] * 2
    use_amp = device == "cuda"
    items = [(e, i, j) for e in encs.values() for (i, j) in windows(e, cfg["W"], cfg["ctx"], None)]
    order = sorted(range(len(items)), key=lambda k: _tok_len(items[k]))
    acc = {k: np.zeros((len(e.ids), n_labels), np.float32) for k, e in encs.items()}; wsum = {k: np.zeros(len(e.ids), np.float32) for k, e in encs.items()}
    dmodel = nn.DataParallel(model) if (device == "cuda" and torch.cuda.device_count() > 1) else model
    p = 0
    while p < len(order):
        part = [items[k] for k in order[p:p + bs]]
        b = make_batch(part, pad_id, n_labels, device)
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pr = torch.softmax(dmodel(b["ids"], b["st"], b["en"], b["sm"], b["ex"]).float(), -1).cpu().numpy()
        except RuntimeError as ex:
            if _is_oom(ex) and bs > 1: torch.cuda.empty_cache(); bs = max(1, bs // 2); continue
            raise
        for r, (e, i, j) in enumerate(part):
            for s, k in enumerate(range(i, j)):
                pos = (s + 0.5) / (j - i); w = 1.0 - 0.8 * abs(2 * pos - 1)
                acc[e.key][k] += w * pr[r, s]; wsum[e.key][k] += w
        p += len(part)
    return {k: acc[k] / np.maximum(wsum[k], 1e-9)[:, None] for k in acc}


# ============================================================================================ training
PROGRESS = dict(total=0.0, done=0.0, skipped=0.0, t0=None)       # work units = documents x epochs, for the overall progress / ETA line


def _hms(sec):
    sec = int(max(0, sec)); return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def progress_line():
    P = PROGRESS
    if not P["total"] or not P["t0"] or P["done"] <= 0: return ""
    el = time.time() - P["t0"]; rate = P["done"] / max(1e-9, el); left = max(0.0, P["total"] - P["done"] - P["skipped"])
    return f"[overall {100 * min(1.0, (P['done'] + P['skipped']) / P['total']):.0f}% | elapsed {_hms(el)} | ETA {_hms(left / rate)}]"


def _tstate(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def fit(model, train_encs, val_encs, cfg, groups, device, n_labels, pad_id, log=print, ckpt_path=None):
    """cfg keys: epochs, W, ctx, bs, accum, wd, warmup, clip, class_power, label_smooth, rare_dup, rare_share, kd_alpha, kd_T, swa_last, save_every, seed.
    Returns (history, best_epoch, best_state, last_state, avg_state, snaps{epoch: state}).  Trains EXACTLY cfg['epochs'] epochs (no early stopping);
    'best' = epoch with the best validation Macro-F1 (only if val_encs is given), 'avg' = mean of the trainable weights of the last swa_last epochs."""
    use_amp = device == "cuda"
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=cfg.get("wd", 0.01)); base_lr = [g["lr"] for g in groups]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cw, prior = class_weights(train_encs, n_labels, cfg.get("class_power", 0.5), min_count=cfg.get("min_count", 50)); cw = cw.to(device)
    rare = {i for i, p in enumerate(prior) if p < cfg.get("rare_share", 0.03)}
    tok_mask = cfg.get("tok_mask", 0.0)
    dmodel = nn.DataParallel(model) if (device == "cuda" and torch.cuda.device_count() > 1) else model
    accum, E = cfg["accum"], cfg["epochs"]
    n_b = len(train_batches(train_encs, cfg, 0, rare)); steps_per_epoch = max(1, n_b // accum); total = steps_per_epoch * E
    warm = max(1, int(cfg.get("warmup", 0.06) * total))
    log(f"  micro-batches/epoch {n_b} (bs {cfg['bs']} x accum {accum}), optimizer steps/epoch {steps_per_epoch}, total {total}; rare labels {sorted(rare)}")
    kd_a, kd_T = cfg.get("kd_alpha", 0.0), cfg.get("kd_T", 2.0)
    train_params = [p for g in groups for p in g["params"]]
    step, ep0, best, best_ep, hist, best_state, avg_state, avg_n = 0, 0, -1.0, -1, [], None, None, 0
    snaps, snap_eps = {}, set(cfg.get("snap_epochs") or [])      # weights kept at these epochs (each gives its own predictions)
    if ckpt_path and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state"], strict=False); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
            step, ep0, best, best_ep, hist = ck["step"], ck["ep"], ck["best"], ck["best_ep"], ck["hist"]
            best_state, avg_state, avg_n = ck["best_state"], ck["avg_state"], ck["avg_n"]; snaps = ck.get("snaps", {})
            PROGRESS["skipped"] += ep0 * len(train_encs); log(f"  resumed from {os.path.basename(ckpt_path)} at epoch {ep0 + 1}/{E}"); del ck
        except Exception as ex:
            log(f"  could not resume ({str(ex)[:100]}) -> training from scratch"); step, ep0, best, best_ep, hist, best_state, avg_state, avg_n = 0, 0, -1.0, -1, [], None, None, 0
    t_save, bs_now = time.time(), cfg["bs"]
    for ep in range(ep0, E):
        model.train(); t0 = time.time(); run, nrun = torch.zeros((), device=device), 0
        if PROGRESS["t0"] is None: PROGRESS["t0"] = t0
        batches = train_batches(train_encs, cfg, cfg.get("seed", 0) * 1000 + ep, rare); arng = np.random.default_rng(cfg.get("seed", 0) * 1000 + ep + 7)
        ep_steps = max(1, len(batches) // accum)      # the number of windows differs slightly from epoch to epoch (random window offsets, oversampling)
        try:
            from tqdm.auto import tqdm as _tqdm
            bar = _tqdm(total=ep_steps, desc=f"epoch {ep + 1}/{E}", mininterval=20, leave=False, dynamic_ncols=True)
        except Exception:
            bar = None
        for s0 in range(0, ep_steps * accum, accum):
            lr_f = (step + 1) / warm if step < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm)))))
            for g, b0 in zip(opt.param_groups, base_lr): g["lr"] = b0 * lr_f
            if not batches[s0:s0 + accum]: break
            for part in batches[s0:s0 + accum]:
                b = make_batch(part, pad_id, n_labels, device, tok_mask, arng)
                try:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        lg = dmodel(b["ids"], b["st"], b["en"], b["sm"], b["ex"]).float()
                    ym = b["y"] != -100
                    ce = F.cross_entropy(lg[ym], b["y"][ym], weight=cw, label_smoothing=cfg.get("label_smooth", 0.0)) if bool(ym.any()) else lg.sum() * 0.0
                    loss = ce
                    if kd_a > 0 and "soft" in b:
                        has = (b["soft"].sum(-1) > 0) & b["sm"]
                        if bool(has.any()):
                            tgt = b["soft"][has].clamp_min(1e-9) ** (1 / kd_T); tgt = tgt / tgt.sum(-1, keepdim=True)     # temper the teacher distribution
                            kd = F.kl_div(F.log_softmax(lg[has] / kd_T, -1), tgt, reduction="batchmean") * kd_T * kd_T
                            frac = has.float().sum() / (ym | has).float().sum().clamp(min=1)
                            loss = (1 - kd_a * frac) * ce + kd_a * frac * kd
                    scaler.scale(loss / accum).backward(); run += ce.detach().float(); nrun += 1
                except RuntimeError as ex:
                    if _is_oom(ex):
                        raise RuntimeError("CUDA out of memory: lower cfg['bs'] (windows per micro-batch) or cfg['W'], and raise cfg['accum'] to keep the same effective batch") from ex
                    raise
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(train_params, cfg.get("clip", 1.0))
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
            if bar is not None:
                bar.update(1)
                if step % 25 == 0: bar.set_postfix(ce=f"{float(run) / max(1, nrun):.3f}")
        if bar is not None: bar.close()
        PROGRESS["done"] += len(train_encs)
        rec = dict(epoch=ep + 1, train_ce=float(run) / max(1, nrun), secs=time.time() - t0)
        if val_encs:
            pr = predict_probs(model, val_encs, cfg, device, n_labels, pad_id); sc = score_split(val_encs, pr, n_labels)
            rec.update(val_macro_F1=sc["all"]["macro_f1"], **{f"val_{d}": sc[d]["macro_f1"] for d in sc if d != "all"})
            if rec["val_macro_F1"] > best: best, best_ep, best_state = rec["val_macro_F1"], ep + 1, _tstate(model)
        if cfg.get("swa_last", 0) and ep + 1 > E - cfg["swa_last"]:
            cur = _tstate(model)
            if avg_state is None: avg_state, avg_n = {k: v.float() for k, v in cur.items()}, 1
            else:
                avg_n += 1
                for k, v in cur.items(): avg_state[k] += (v.float() - avg_state[k]) / avg_n
        if ep + 1 in snap_eps: snaps[ep + 1] = _tstate(model)
        hist.append(rec)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()) +
            f"  | epoch {ep + 1}/{E}, run ETA {_hms((time.time() - t0) * (E - ep - 1))}  " + progress_line())
        if ckpt_path and ep + 1 < E and time.time() - t_save >= cfg.get("save_every", 1800):
            torch.save(dict(state=_tstate(model), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step, ep=ep + 1, best=best, best_ep=best_ep,
                            hist=hist, best_state=best_state, avg_state=avg_state, avg_n=avg_n, snaps=snaps), ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path); t_save = time.time(); log(f"  [saved resumable checkpoint after epoch {ep + 1}]")
    last_state = _tstate(model)
    if best_state is None: best_state, best_ep = last_state, len(hist)
    if avg_state is not None: avg_state = {k: v.to(last_state[k].dtype) if last_state[k].is_floating_point() else last_state[k] for k, v in avg_state.items()}
    if ckpt_path and os.path.exists(ckpt_path): os.remove(ckpt_path)        # finished: nothing left to resume
    return hist, best_ep, best_state, last_state, avg_state, snaps


def load_state(model, state):
    miss = model.load_state_dict(state, strict=False); assert not miss.unexpected_keys, miss.unexpected_keys


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ============================================================================================ output files
def save_probs(path, probs):
    keys = sorted(probs); np.savez_compressed(path, keys=np.array(keys), **{f"p{i}": probs[k].astype(np.float16) for i, k in enumerate(keys)})


def load_probs(path):
    z = np.load(path, allow_pickle=True); return {str(k): z[f"p{i}"].astype(np.float32) for i, k in enumerate(z["keys"])}


def avg_probs(plist):
    return {k: sum(p[k] for p in plist) / len(plist) for k in plist[0]}


def predictions_for(test_encs, probs, labels, prior, tau, logT=None, lam=0.0, banned=()):
    """{official doc id: [label string per sentence]}.  Stops if a CL id equals an IT id (one prediction.json cannot hold both)."""
    pred = {}
    for k, e in test_encs.items():
        assert e.id not in pred, (f"document id {e.id!r} occurs in BOTH CL and IT test files - one prediction.json cannot hold both. "
                                  "Look at the evaluation script of the course to see how the two domains must be combined, then change this function.")
        lab = decode(probs[k], prior, tau, logT, lam, banned); pred[e.id] = [labels[int(i)] for i in lab]
    return pred


def check_prediction(pred, test_docs, labels):
    ids_t = {d["id"] for d in test_docs.values()}
    assert ids_t == set(pred), f"id mismatch: missing {sorted(ids_t - set(pred))[:3]} unknown {sorted(set(pred) - ids_t)[:3]}"
    lens = {d["id"]: len(d["sents"]) for d in test_docs.values()}; vs = set(labels)
    for k, v in pred.items():
        assert len(v) == lens[k], f"{k}: {len(v)} labels for {lens[k]} sentences"
        assert all(l in vs for l in v), f"{k}: label not in label_vocab"
    return True


def write_submission(pred, out_zip):
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z: z.writestr("prediction.json", json.dumps(pred, ensure_ascii=False))
    with zipfile.ZipFile(out_zip) as z: assert z.namelist() == ["prediction.json"]
    return out_zip


def plot_confusion(cm, labels, path, title=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cm = np.array(cm, float); R = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("gold (row-normalised)"); ax.set_title(title); fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ============================================================================================ experiment driver
def run_experiment(name, build, cfg, data, out_dir, work_dir, resume_dirs=(), log=print, soft_train=None, taus=(0.0, 0.5, 1.0),
                   dev_seeds=(0,), full_seeds=(0,), stages=("dev", "full")):
    """build(seed) -> (model, groups, info).  data: dict(labels, train, dev, test) of Enc dicts + raw docs under data['raw'].
    soft_train: optional {"dev": {key: [n,K] probs}, "full": {...}} teacher distributions for the training documents (knowledge distillation);
                the student then learns from gold labels AND the teacher (cfg kd_alpha, kd_T).  cfg['dump_train']=True saves this model's own
                probabilities on its training documents ({name}_{stage}_train_soft.npz) so that it can serve as teacher.
    Stage 'dev'  : train on the train documents, evaluate every epoch on the dev documents -> best / final / avg weights, dev tables, test predictions.
    Stage 'full' : retrain on train + dev with the same number of epochs (no validation), test predictions with final / avg weights.
    Writes  {name}__{stage}_{kind}__tau{t}_submission.zip, probabilities (.npz) and {name}_summary.json."""
    os.makedirs(out_dir, exist_ok=True); os.makedirs(work_dir, exist_ok=True)
    labels, K, pad_id = data["labels"], len(data["labels"]), data["pad_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, prior = class_weights({**data["train"], **data["dev"]}, K, min_count=cfg.get("min_count", 50))
    summary = dict(name=name, labels=labels, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}, stages={})
    n_docs = {"dev": len(data["train"]), "full": len(data["train"]) + len(data["dev"])}
    PROGRESS.update(total=cfg["epochs"] * (("dev" in stages) * n_docs["dev"] * len(dev_seeds) + ("full" in stages) * n_docs["full"] * len(full_seeds)), done=0.0, skipped=0.0, t0=None)

    def have(fn):
        for d in (work_dir,) + tuple(resume_dirs):
            p = os.path.join(d, fn)
            if os.path.exists(p): return p
        return None

    cnt_all = label_counts({**data["train"], **data["dev"]}, K); cnt_tr = label_counts(data["train"], K)
    thr = cfg.get("never_predict_below", 0)
    banned = {"dev": tuple(int(i) for i in np.where(cnt_tr < thr)[0]), "full": tuple(int(i) for i in np.where(cnt_all < thr)[0])}
    log("labels that are never predicted (fewer than %s training sentences): %s" % (thr, [labels[i] for i in banned["full"]] or "none"))
    lams = list(cfg.get("vit_lams") or [0.0]); vs = lambda l: f"_vit{l:g}" if l else ""
    def emit(stage, kind, probs_test, logT):
        for t in taus:
            for l in lams:
                pred = predictions_for(data["test"], probs_test, labels, prior, t, logT, l, banned[stage]); check_prediction(pred, data["raw"]["test"], labels)
                fn = f"{name}__{stage}_{kind}__tau{t:g}{vs(l)}_submission.zip"; write_submission(pred, os.path.join(out_dir, fn)); log(f"    wrote {fn}")

    for stage in [s for s in ("dev", "full") if s in stages]:
        seeds = dev_seeds if stage == "dev" else full_seeds
        log(f"\n===== {name}: stage '{stage}' ({'train -> dev' if stage == 'dev' else 'train + dev, all documents'}), seeds {list(seeds)} =====")
        from collections import defaultdict
        per_kind, per_kind_dev, hist_all = defaultdict(list), defaultdict(list), []
        logT = transitions({**data["train"], **(data["dev"] if stage == "full" else {})}, K)
        for seed in seeds:
            fn = f"{name}_{stage}_s{seed}.npz"; got = have(fn)
            if got:
                z = np.load(got, allow_pickle=True); log(f"  seed {seed}: found finished run {fn} -> skipped"); PROGRESS["skipped"] += cfg["epochs"] * n_docs[stage]
                for kind in [f[:-10] for f in z.files if f.endswith("_test_keys")]:
                    if True:
                        per_kind[kind].append({str(k): z[f"{kind}_test_{i}"].astype(np.float32) for i, k in enumerate(z[f"{kind}_test_keys"])})
                        if stage == "dev": per_kind_dev[kind].append({str(k): z[f"{kind}_dev_{i}"].astype(np.float32) for i, k in enumerate(z[f"{kind}_dev_keys"])})
                hist_all.append(json.loads(str(z["hist"]))); continue
            seed_all(seed); model, groups, info = build(seed); model.to(device)
            tr, al = count_params(model); log(f"  seed {seed}: trainable parameters {tr:,} of {al:,} ({100 * tr / al:.2f} %)  {info or ''}")
            train = dict(data["train"]);
            if stage == "full": train.update(data["dev"])
            if soft_train: train.update(with_soft(train, soft_train[stage], keep_gold=True))
            c = dict(cfg, seed=seed)
            hist, best_ep, bst, lst, ast, snaps = fit(model, train, data["dev"] if stage == "dev" else None, c, groups, device, K, pad_id, log, os.path.join(work_dir, f"{name}_{stage}_s{seed}.resume.pt"))
            store, kinds = {}, ([("best", bst), ("final", lst), ("avg", ast)] if stage == "dev" else [("final", lst), ("avg", ast)])
            kinds += [(f"ep{e}", st) for e, st in sorted(snaps.items()) if e != cfg["epochs"]]      # the snapshot at the last epoch is 'final'
            kinds = [kv for kv in kinds if kv[1] is not None]
            for kind, st in kinds:
                if st is None: continue
                load_state(model, st)
                pt = predict_probs(model, data["test"], c, device, K, pad_id); per_kind[kind].append(pt)
                store[f"{kind}_test_keys"] = np.array(sorted(pt)); store.update({f"{kind}_test_{i}": pt[k].astype(np.float16) for i, k in enumerate(sorted(pt))})
                if stage == "dev":
                    pd_ = predict_probs(model, data["dev"], c, device, K, pad_id); per_kind_dev[kind].append(pd_)
                    store[f"{kind}_dev_keys"] = np.array(sorted(pd_)); store.update({f"{kind}_dev_{i}": pd_[k].astype(np.float16) for i, k in enumerate(sorted(pd_))})
            if cfg.get("dump_train") and lst is not None:
                load_state(model, lst); ptr = predict_probs(model, train, c, device, K, pad_id); save_probs(os.path.join(out_dir, f"{name}_{stage}_s{seed}_train_soft.npz"), ptr)
            np.savez_compressed(os.path.join(work_dir, fn), hist=json.dumps(hist), best_ep=best_ep, **store); hist_all.append(hist)
            del model
            if device == "cuda": torch.cuda.empty_cache()
        eps = sorted((k for k in per_kind if re.fullmatch(r"ep\d+", k)), key=lambda k: int(k[2:]))
        if eps and per_kind.get("final"):          # 'snapens' = average of the probabilities of all kept epoch snapshots and the final epoch (cheap variance reduction)
            ks = eps + ["final"]
            per_kind["snapens"] = [avg_probs([per_kind[k][i] for k in ks]) for i in range(len(per_kind["final"]))]
            if stage == "dev": per_kind_dev["snapens"] = [avg_probs([per_kind_dev[k][i] for k in ks]) for i in range(len(per_kind_dev["final"]))]
        info_stage = dict(history=hist_all, scores={})
        for kind in sorted(per_kind, key=lambda k: (k not in ("best", "final", "avg"), k)):
            if not per_kind[kind]: continue
            pt = avg_probs(per_kind[kind]); save_probs(os.path.join(out_dir, f"{name}_{stage}_{kind}_test_probs.npz"), pt)
            if stage == "dev":
                pdv = avg_probs(per_kind_dev[kind]); save_probs(os.path.join(out_dir, f"{name}_dev_{kind}_dev_probs.npz"), pdv)
                for t in taus:
                  for l in lams:
                    sc = score_split(data["dev"], pdv, K, prior, t, logT=logT, lam=l, banned=banned[stage]); info_stage["scores"][f"{kind}_tau{t:g}{vs(l)}"] = {d: {k: v for k, v in s.items()} for d, s in sc.items()}
                    log(f"  dev Macro-F1 [{kind:5s} tau {t:g}{' viterbi ' + format(l, 'g') if l else ''}]  all {sc['all']['macro_f1']:.4f}  " + "  ".join(f"{d} {sc[d]['macro_f1']:.4f}" for d in sc if d != 'all') + f"  (all 13 labels: {sc['all']['macro_f1_all13']:.4f})")
                sc0 = info_stage["scores"][f"{kind}_tau{taus[0]:g}"]["all"]
                log("    per label (first tau, no viterbi):  " + "  ".join(f"{l} F1 {f:.2f} (n={int(n)})" for l, f, n in zip(labels, sc0["per_label"]["F1"], sc0["per_label"]["support"])))
                plot_confusion(sc0["confusion"], labels, os.path.join(out_dir, f"{name}_dev_{kind}_confusion.png"), f"{name} dev {kind}")
            emit(stage, kind, pt, logT)
        summary["stages"][stage] = info_stage
        json.dump(summary, open(os.path.join(out_dir, f"{name}_summary.json"), "w"), indent=1)
    return summary