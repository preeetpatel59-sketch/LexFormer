"""Shared Phase-2 L-NER pipeline (data, word segmentation, BIO labels, windows, head, trainer,
strict macro-F1 scorer, decoding, submission writer).  Used by all four notebooks.

Plain-language summary of the design (so you can explain it in the viva):
  1. The task is scored on CHARACTER offsets, but the models read BPE tokens.  We therefore
     cut every document into small WORDS (letters / digits / punctuation, keeping char offsets)
     and give every word one BIO tag.  Word boundaries -> exact character spans, so the strict
     metric is reachable (oracle recall is printed by `oracle_check`).
  2. The backbone (your Phase-1 model) turns tokens into vectors; each word takes the vector of
     its LAST token (a left-to-right model has only then seen the whole word).  A small BiGRU
     head then reads the word vectors both ways, so each word also sees its right-hand context
     (the backbone itself can only look left), followed by a linear layer to 25 tags.
  3. Long documents are cut into overlapping token windows; at test time the overlapping
     predictions are averaged with a weight that favours the middle of each window.
  4. BIO tags are decoded with Viterbi under the rule "I-X can only follow B-X / I-X".
"""
import os, re, json, glob, math, time, random, zipfile, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ["APP", "RESP", "A.COUNSEL", "R.COUNSEL", "JUDGE", "WIT", "AUTH", "COURT", "STAT", "PREC", "DATE", "CASENO"]
TAGS = ["O"] + [f"{p}-{l}" for l in LABELS for p in ("B", "I")]
T2I = {t: i for i, t in enumerate(TAGS)}
NT = len(TAGS)
RARE = ("WIT", "A.COUNSEL", "R.COUNSEL", "APP", "RESP")
# letters | digits | single punctuation / symbol | underscore.  Digits are split from letters because the
# data has footnote numbers glued to words ("Pradesh1") and dates glued to words ("JUDGMENT08/12/1994").
WORD_RE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]|_")


# ----------------------------------------------------------------------------- data
def find_file(name, roots=("/kaggle/input", "/kaggle/working", ".")):
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", name), recursive=True)
        hits = [h for h in hits if "__MACOSX" not in h]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def load_train_docs():
    """-> dict doc_id -> {"text", "spans": [(s,e,label)], "fold": 1|2}"""
    docs = {}
    for f in (1, 2):
        tp, gp = find_file(f"fold{f}-text.json"), find_file(f"fold{f}-gold.json")
        assert tp and gp, (f"fold{f}-text.json / fold{f}-gold.json not found under /kaggle/input - "
                           "attach the dataset that contains the Phase-2 Train files")
        T, G = json.load(open(tp)), json.load(open(gp))
        assert set(T) == set(G), f"fold{f}: text ids and gold ids differ"
        for k in T:
            assert k not in docs, f"duplicate doc id {k} across folds"
            sp = [(int(a), int(b), l) for a, b, l, *_ in G[k]]
            for s, e, l in sp:
                assert l in LABELS and 0 <= s < e <= len(T[k]), (k, s, e, l)
            docs[k] = {"text": T[k], "spans": sorted(sp), "fold": f}
    return docs


def load_test_docs():
    p = find_file("fold3-text.json")
    if not p:
        return None
    T = json.load(open(p))
    return {k: {"text": v, "spans": []} for k, v in T.items()}


def make_split(docs, n_val=14, seed=0, tries=4000):
    """Document-level hold-out that keeps rare labels in validation (random search over doc subsets,
    maximising the smallest per-label entity count in the hold-out).  Returns (train_ids, val_ids)."""
    ids = sorted(docs)
    cnt = {k: np.array([sum(1 for s in docs[k]["spans"] if s[2] == l) for l in LABELS]) for k in ids}
    rng = random.Random(seed)
    best, bscore = None, -1
    tot = sum(cnt.values())
    for _ in range(tries):
        v = rng.sample(ids, n_val)
        c = sum(cnt[k] for k in v)
        # want every label present with >= ~15% of its total and the smallest label as large as possible
        score = (c / np.maximum(tot, 1)).min() - 0.5 * abs((c / np.maximum(tot, 1)).mean() - n_val / len(ids))
        if score > bscore:
            best, bscore = v, score
    val = sorted(best)
    return [k for k in ids if k not in set(val)], val


# ----------------------------------------------------------------------------- words & tags
def segment(text):
    m = [(x.start(), x.end()) for x in WORD_RE.finditer(text)]
    ws = np.array([a for a, _ in m], dtype=np.int64)
    we = np.array([b for _, b in m], dtype=np.int64)
    return ws, we


def tag_words(ws, we, spans):
    """BIO tag id per word.  A span marks every word that overlaps it (exact when boundaries align)."""
    tags = np.zeros(len(ws), dtype=np.int64)
    for s, e, l in spans:
        i0 = int(np.searchsorted(we, s, side="right"))   # first word ending after s
        i1 = int(np.searchsorted(ws, e, side="left"))    # words starting before e
        if i1 <= i0:
            continue
        tags[i0] = T2I["B-" + l]
        tags[i0 + 1:i1] = T2I["I-" + l]
    return tags


def spans_from_tags(tag_ids, ws, we):
    out, cur = [], None
    for i, t in enumerate(tag_ids):
        tg = TAGS[t]
        if tg == "O":
            if cur: out.append(cur); cur = None
        elif tg[0] == "B":
            if cur: out.append(cur)
            cur = [int(ws[i]), int(we[i]), tg[2:]]
        else:  # I-
            if cur and cur[2] == tg[2:]:
                cur[1] = int(we[i])
            else:
                if cur: out.append(cur)
                cur = [int(ws[i]), int(we[i]), tg[2:]]
    if cur: out.append(cur)
    return [tuple(x) for x in out]


_TRANS = None


def _trans():
    global _TRANS
    if _TRANS is None:
        m = np.zeros((NT, NT), dtype=np.float32)
        for b, tb in enumerate(TAGS):
            if tb.startswith("I-"):
                for a, ta in enumerate(TAGS):
                    if ta[2:] != tb[2:] or ta == "O":
                        m[a, b] = -1e4
        start = np.array([-1e4 if t.startswith("I-") else 0.0 for t in TAGS], dtype=np.float32)
        _TRANS = (m, start)
    return _TRANS


def viterbi(logp):
    """Best BIO path under the constraint that I-X follows only B-X / I-X."""
    n = logp.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    tr, start = _trans()
    score = logp[0] + start
    back = np.zeros((n, NT), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + tr
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t]
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode(logp, ws, we, mode="viterbi"):
    path = viterbi(logp) if mode == "viterbi" else logp.argmax(1)
    return spans_from_tags(path, ws, we)


# ----------------------------------------------------------------------------- strict macro-F1
def strict_scores(gold, pred):
    """gold/pred: {doc_id: [(start,end,label), ...]}.  A prediction counts only if start, end AND label match.
    Returns dict with per-label P/R/F1 and macro averages (mean over the 12 labels)."""
    tp = {l: 0 for l in LABELS}; fp = dict(tp); fn = dict(tp)
    for d in gold:
        g = {(int(a), int(b), l) for a, b, l, *_ in gold[d]}
        p = {(int(a), int(b), l) for a, b, l, *_ in pred.get(d, [])}
        for x in g & p: tp[x[2]] += 1
        for x in p - g: fp[x[2]] += 1
        for x in g - p: fn[x[2]] += 1
    per = {}
    for l in LABELS:
        P = tp[l] / (tp[l] + fp[l]) if tp[l] + fp[l] else 0.0
        R = tp[l] / (tp[l] + fn[l]) if tp[l] + fn[l] else 0.0
        per[l] = dict(P=P, R=R, F1=(2 * P * R / (P + R) if P + R else 0.0), tp=tp[l], fp=fp[l], fn=fn[l])
    out = {"per_label": per,
           "macro_P": float(np.mean([per[l]["P"] for l in LABELS])),
           "macro_R": float(np.mean([per[l]["R"] for l in LABELS])),
           "macro_F1": float(np.mean([per[l]["F1"] for l in LABELS]))}
    T, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    mp, mr = T / max(1, T + FP), T / max(1, T + FN)
    out["micro_F1"] = 2 * mp * mr / max(1e-9, mp + mr)
    return out


def print_scores(sc, title=""):
    print(title, "strict macro-F1 %.4f  (P %.4f  R %.4f)  micro-F1 %.4f" % (sc["macro_F1"], sc["macro_P"], sc["macro_R"], sc["micro_F1"]))
    for l in LABELS:
        r = sc["per_label"][l]
        print("   %-10s F1 %.3f  P %.3f  R %.3f   tp %4d fp %4d fn %4d" % (l, r["F1"], r["P"], r["R"], r["tp"], r["fp"], r["fn"]))


def oracle_check(docs, ids):
    """Upper bound of the word segmentation: re-build the gold spans from gold BIO tags and score them."""
    pred, gold = {}, {}
    for k in ids:
        ws, we = segment(docs[k]["text"])
        pred[k] = spans_from_tags(tag_words(ws, we, docs[k]["spans"]), ws, we)
        gold[k] = docs[k]["spans"]
    return strict_scores(gold, pred)


# ----------------------------------------------------------------------------- encoding documents
class Enc:
    """One document: tokens + char offsets, words, word->token links, optional gold tags."""

    def __init__(self, doc_id, text, tok, spans=None, soft=None):
        self.id, self.text, self.spans = doc_id, text, spans or []
        ids, offs = tok.encode_with_offsets(text)
        self.ids = np.asarray(ids, dtype=np.int64)
        offs = np.asarray(offs, dtype=np.int64).reshape(-1, 2)
        self.ws, self.we = segment(text)
        starts, ends = offs[:, 0], offs[:, 1]
        n = len(self.ids)
        # last token that starts before the word's end (it has seen the whole word); first token ending after word start
        self.wl = np.clip(np.searchsorted(starts, self.we, side="left") - 1, 0, n - 1)
        self.wf = np.clip(np.searchsorted(ends, self.ws, side="right"), 0, n - 1)
        self.wf = np.minimum(self.wf, self.wl)
        self.tags = tag_words(self.ws, self.we, self.spans) if spans is not None else None
        self.soft = soft          # optional teacher probs [n_words, NT] (knowledge distillation)

    @property
    def n_words(self):
        return len(self.ws)


def build_encs(docs, ids, tok):
    t0 = time.time()
    out = [Enc(k, docs[k]["text"], tok, docs[k].get("spans", [])) for k in ids]
    print(f"encoded {len(out)} docs, {sum(len(e.ids) for e in out):,} tokens, {sum(e.n_words for e in out):,} words in {time.time()-t0:.0f}s")
    return out


def token_stats(encs):
    r = np.mean([len(e.ids) / max(1, len(e.text)) for e in encs])
    return dict(tokens_per_char=float(r), chars_per_token=float(1 / r))


# ----------------------------------------------------------------------------- windows & batches
def windows_for(enc, W, stride, shift=0):
    """(token_start, token_end) windows covering the document."""
    n = len(enc.ids)
    if n <= W:
        return [(0, n)]
    w, a = [], shift % stride if shift else 0
    if a: w.append((0, min(W, n)))
    while True:
        b = min(a + W, n)
        w.append((a, b))
        if b >= n: break
        a += stride
    return w


def window_words(enc, a, b):
    """Indices of words that lie completely inside token window [a,b)."""
    m = (enc.wf >= a) & (enc.wl < b)
    return np.nonzero(m)[0]


CTX_TOKENS = 0     # header context: every window is preceded by the first CTX_TOKENS tokens of its document (set by the notebook)


def make_batch(items, double, sep_id, pad_id, device):
    """items: list of (enc, a, b, word_idx).  Builds the padded tensors for one forward pass.
    double=True: the window is written twice (w SEP w); word features are read from the SECOND copy,
    so a left-to-right backbone has already read the whole window before it 'sees' each word."""
    H = CTX_TOKENS
    assert not (H and double), "header context and double-pass cannot be combined"
    L = max((b - a) for _, a, b, _ in items) + (H + 1 if H else 0)
    TL = (2 * L + 1) if double else L
    Wm = max(1, max(len(wi) for *_, wi in items))
    B = len(items)
    ids = np.full((B, TL), pad_id, dtype=np.int64)
    widx = np.zeros((B, Wm), dtype=np.int64)
    wmask = np.zeros((B, Wm), dtype=bool)
    tags = np.full((B, Wm), -100, dtype=np.int64)
    soft = None
    if any(e.soft is not None for e, *_ in items):
        soft = np.zeros((B, Wm, NT), dtype=np.float32)
    for i, (e, a, b, wi) in enumerate(items):
        off = 0
        if H and a > 0:
            # text before the window: the document START is always visible (parties, case header).  If the window begins within the first H
            # tokens the text is simply contiguous; otherwise the first H tokens + a separator are put in front of the window.
            if a <= H:
                seg = e.ids[:b]
                n = len(seg); ids[i, :n] = seg
                k = len(wi); widx[i, :k] = e.wl[wi]; wmask[i, :k] = True
                if e.tags is not None: tags[i, :k] = e.tags[wi]
                if soft is not None and e.soft is not None: soft[i, :k] = e.soft[wi]
                continue
            seg = np.concatenate([e.ids[:H], [sep_id], e.ids[a:b]]); n = len(seg)
            ids[i, :n] = seg
            off = H + 1
        else:
            seg = e.ids[a:b]; n = len(seg)
            ids[i, :n] = seg
        if double:
            ids[i, n] = sep_id
            ids[i, n + 1:2 * n + 1] = seg
            off = n + 1
        k = len(wi)
        widx[i, :k] = e.wl[wi] - a + off
        wmask[i, :k] = True
        if e.tags is not None: tags[i, :k] = e.tags[wi]
        if soft is not None and e.soft is not None: soft[i, :k] = e.soft[wi]
    t = lambda x: torch.from_numpy(x).to(device)
    out = dict(ids=t(ids), widx=t(widx), wmask=t(wmask), tags=t(tags))
    if soft is not None: out["soft"] = t(soft)
    return out


def train_items(encs, W, stride, epoch_seed, rare_dup=1, min_words=1):
    """All overlapping windows of all docs with a random shift per epoch.  Windows that contain a rare
    label (WIT / counsel / APP / RESP) are repeated `rare_dup` extra times (class balancing for macro-F1)."""
    rng = random.Random(epoch_seed)
    items = []
    rare_ids = {T2I["B-" + l] for l in RARE}
    for e in encs:
        for a, b in windows_for(e, W, stride, shift=rng.randrange(stride)):
            wi = window_words(e, a, b)
            if len(wi) < min_words: continue
            items.append((e, a, b, wi))
            if rare_dup and e.tags is not None and any(int(t) in rare_ids for t in e.tags[wi]):
                items.extend([(e, a, b, wi)] * rare_dup)
    rng.shuffle(items)
    return items


# ----------------------------------------------------------------------------- model
class NERModel(nn.Module):
    """backbone hidden states -> pick word vectors -> BiGRU -> tag logits."""

    def __init__(self, bb, gru_hidden=256, dropout=0.2, pool="last", double=False, use_gru=True, sep_id=1):
        super().__init__()
        self.bb_model = bb.model
        self.bb = bb
        self.pool, self.double, self.use_gru, self.sep_id = pool, double, use_gru, sep_id
        d = bb.d_model
        self.drop = nn.Dropout(dropout)
        if use_gru:
            self.gru = nn.GRU(d, gru_hidden, batch_first=True, bidirectional=True)
            dout = 2 * gru_hidden
        else:
            dout = d
        self.out = nn.Linear(dout, NT)

    def forward(self, ids, widx, wmask):
        # DataParallel copies self.bb_model per GPU but not the plain Backbone object, so point a shallow copy of the
        # Backbone at THIS replica's model before calling hidden().
        shim = copy.copy(self.bb); shim.model = self.bb_model
        h = shim.hidden(ids)                                   # [B,T,d]
        idx = widx.unsqueeze(-1).expand(-1, -1, h.size(-1))
        x = torch.gather(h, 1, idx)                            # [B,W,d]  vector of each word's last token
        x = self.drop(x.float())
        if self.use_gru:
            lens = wmask.sum(1).clamp(min=1).cpu()
            pk = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
            y, _ = self.gru(pk)
            x, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=widx.size(1))
            x = self.drop(x)
        return self.out(x)                                     # [B,W,NT]


def head_param_names(model):
    return [n for n, _ in model.named_parameters() if not n.startswith("bb_model.")]


def count_params(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    al = sum(p.numel() for p in model.parameters())
    return tr, al


# ----------------------------------------------------------------------------- inference
def _is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@torch.no_grad()
def predict_probs(model, encs, W, stride, bs=8, double=False, pad_id=0, sep_id=1, device="cuda", use_amp=True):
    """-> list of arrays [n_words, NT] with PROBABILITIES, averaged over overlapping windows
    (weight = distance to the nearer window edge + 1, so words near the middle count more)."""
    model.eval()
    outs = [np.zeros((e.n_words, NT), dtype=np.float32) for e in encs]
    wsum = [np.zeros(e.n_words, dtype=np.float32) for e in encs]
    items = []
    for di, e in enumerate(encs):
        for a, b in windows_for(e, W, stride):
            wi = window_words(e, a, b)
            if len(wi): items.append((di, e, a, b, wi))
    items.sort(key=lambda x: len(x[1].ids[x[2]:x[3]]))
    i, cur = 0, bs
    while i < len(items):
        chunk = items[i:i + cur]
        batch = make_batch([(e, a, b, wi) for _, e, a, b, wi in chunk], double, sep_id, pad_id, device)
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp and device != "cpu"):
                lg = model(batch["ids"], batch["widx"], batch["wmask"])
        except RuntimeError as ex:
            if _is_oom(ex) and cur > 1:
                torch.cuda.empty_cache(); cur = max(1, cur // 2); print(f"  OOM in inference -> batch {cur}"); continue
            raise
        pr = torch.softmax(lg.float(), -1).cpu().numpy()
        for j, (di, e, a, b, wi) in enumerate(chunk):
            k = len(wi)
            pos = np.arange(k)
            w = (np.minimum(pos, k - 1 - pos) + 1).astype(np.float32)
            outs[di][wi] += pr[j, :k] * w[:, None]
            wsum[di][wi] += w
        i += len(chunk)
    for o, s in zip(outs, wsum):
        miss = s == 0
        o[~miss] /= s[~miss][:, None]
        if miss.any(): o[miss, 0] = 1.0     # words never covered (should not happen) -> "O"
    return outs


def probs_to_spans(encs, probs, mode="viterbi"):
    return {e.id: decode(np.log(np.clip(p, 1e-9, 1)), e.ws, e.we, mode) for e, p in zip(encs, probs)}


def evaluate(model, encs, W, stride, bs=8, double=False, pad_id=0, sep_id=1, device="cuda", mode="viterbi"):
    probs = predict_probs(model, encs, W, stride, bs, double, pad_id, sep_id, device)
    pred = probs_to_spans(encs, probs, mode)
    gold = {e.id: e.spans for e in encs}
    return strict_scores(gold, pred), probs, pred


# ----------------------------------------------------------------------------- training
def tag_class_weights(encs, power=0.5, cap=6.0):
    cnt = np.ones(NT)
    for e in encs:
        cnt += np.bincount(e.tags[e.tags >= 0], minlength=NT)
    ent = cnt[1:]
    w = np.ones(NT)
    ref = np.median(ent)
    w[1:] = np.clip((ref / ent) ** power, 0.5, cap)
    return torch.tensor(w, dtype=torch.float32)


def _tstate(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if _trainable_key(model, k)}


PROGRESS = dict(total=0.0, done=0.0, skipped=0.0, t0=None)     # work units = documents x epochs; set by ner_opt.plan(); drives the overall progress / ETA line


def _hms(sec):
    sec = int(max(0, sec)); return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def progress_line():
    P = PROGRESS
    if not P["total"] or not P["t0"] or P["done"] <= 0: return ""
    el = time.time() - P["t0"]; rate = P["done"] / max(1e-9, el); left = max(0.0, P["total"] - P["done"] - P["skipped"])
    return f"[overall {100 * min(1.0, (P['done'] + P['skipped']) / P['total']):.0f}% | elapsed {_hms(el)} | ETA {_hms(left / rate)}]"


def fit(model, train_encs, val_encs, cfg, param_groups, device="cuda", log=print):
    """cfg keys: epochs, W, stride, bs (windows per step per call), accum, warmup, double, rare_dup, class_power,
    kd_alpha, kd_T, patience (<=0: never stop early), eval_from, seed, pad_id, sep_id, amp.
    Long-run extras: ckpt_path + save_every (seconds; the run is resumable from the last save), swa_last (average the trainable weights of the
    last N epochs), snapshot_epochs + snapshot_fn(epoch, model) (called after those epochs), return_last (also return final / averaged weights).
    Returns (history, best_epoch, best_state) or, with return_last, (history, best_epoch, best_state, {"last": state, "avg": state|None})."""
    use_amp = cfg.get("amp", True) and device != "cpu"
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), weight_decay=cfg.get("wd", 0.01))
    base_lr = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cw = tag_class_weights(train_encs, cfg.get("class_power", 0.5)).to(device)
    dmodel = nn.DataParallel(model) if (device == "cuda" and torch.cuda.device_count() > 1) else model
    hint = cfg.get("bs_state")                       # shared dict: remembers the largest micro-batch that fits, so later runs don't re-trigger OOM
    bs, accum = (min(cfg["bs"], hint["bs"]) if hint else cfg["bs"]), cfg["accum"]
    eff = cfg["bs"] * accum                          # effective batch (windows per optimizer step) stays constant even if bs is halved
    n_items = len(train_items(train_encs, cfg["W"], cfg["stride"], 0, cfg.get("rare_dup", 1)))
    steps_per_epoch = max(1, n_items // eff)
    total = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(cfg.get("warmup", 0.06) * total))
    log(f"windows/epoch {n_items}, optimizer steps/epoch {steps_per_epoch}, total {total}, micro-batch {bs} x accum {accum}")
    step, best, best_ep, bad, hist, best_state = 0, -1.0, -1, 0, [], None
    avg_state, avg_n, ep0 = None, 0, 0
    kd_a, kd_T = cfg.get("kd_alpha", 0.0), cfg.get("kd_T", 2.0)
    train_params = [p for g in param_groups for p in g["params"]]
    patience = cfg.get("patience", 4)
    swa_last, snaps = int(cfg.get("swa_last", 0)), set(cfg.get("snapshot_epochs") or ())
    ckpt, save_every = cfg.get("ckpt_path"), float(cfg.get("save_every", 1800))
    if ckpt and os.path.exists(ckpt):                # resume a run that was interrupted (Kaggle session ended / crashed)
        try:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state"], strict=False); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
            step, ep0, best, best_ep, bad, hist = ck["step"], ck["ep"], ck["best"], ck["best_ep"], ck["bad"], ck["hist"]
            best_state, avg_state, avg_n = ck["best_state"], ck["avg_state"], ck["avg_n"]
            log(f"  resumed from {os.path.basename(ckpt)} at epoch {ep0 + 1}/{cfg['epochs']}"); del ck
            PROGRESS["skipped"] += ep0 * len(train_encs)
        except Exception as ex:
            log(f"  could not resume from {ckpt} ({str(ex)[:100]}) -> training from scratch"); step, ep0, best, best_ep, bad, hist, best_state, avg_state, avg_n = 0, 0, -1.0, -1, 0, [], None, None, 0
    t_save = time.time()
    for ep in range(ep0, cfg["epochs"]):
        model.train()
        items = train_items(train_encs, cfg["W"], cfg["stride"], cfg.get("seed", 0) * 1000 + ep, cfg.get("rare_dup", 1))
        t0, run, nrun = time.time(), torch.zeros((), device=device), 0
        if PROGRESS["t0"] is None: PROGRESS["t0"] = t0
        try:
            from tqdm.auto import tqdm as _tqdm
            bar = _tqdm(total=steps_per_epoch, desc=f"epoch {ep + 1}/{cfg['epochs']}", mininterval=20, leave=False, dynamic_ncols=True)
        except Exception:
            bar = None
        i = 0
        while i + eff <= len(items) or (i == 0 and len(items)):
            lr_f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            lr_f = max(lr_f, 0.02) if step >= warm else lr_f
            for g, b0 in zip(opt.param_groups, base_lr): g["lr"] = b0 * lr_f
            micro = items[i:i + eff]; i += eff
            j = 0
            while j < len(micro):
                part = micro[j:j + bs]
                batch = make_batch(part, cfg.get("double", False), cfg.get("sep_id", 1), cfg.get("pad_id", 0), device)
                try:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        lg = dmodel(batch["ids"], batch["widx"], batch["wmask"]).float()
                    mask = batch["tags"] != -100
                    ce = F.cross_entropy(lg[mask], batch["tags"][mask], weight=cw, label_smoothing=cfg.get("label_smooth", 0.0))
                    loss = ce
                    if kd_a > 0 and "soft" in batch:
                        lp = F.log_softmax(lg[mask] / kd_T, -1)
                        tgt = batch["soft"][mask]
                        tgt = tgt.clamp_min(1e-9) ** (1 / kd_T); tgt = tgt / tgt.sum(-1, keepdim=True)   # temper teacher probs
                        kd = F.kl_div(lp, tgt, reduction="batchmean") * kd_T * kd_T
                        loss = (1 - kd_a) * ce + kd_a * kd
                    scaler.scale(loss * len(part) / len(micro)).backward()
                    run += ce.detach().float(); nrun += 1                  # no per-batch GPU->CPU sync (speed)
                    j += len(part)
                except RuntimeError as ex:
                    if dmodel is not model and not _is_oom(ex):
                        log(f"  DataParallel failed ({str(ex)[:120]}) -> continuing on a single GPU")
                        dmodel = model; opt.zero_grad(set_to_none=True); j = 0; continue
                    if _is_oom(ex) and bs > 1:
                        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                        bs = max(1, bs // 2)
                        if hint is not None: hint["bs"] = bs
                        log(f"  OOM -> micro-batch {bs}"); j = 0; continue
                    raise
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params, cfg.get("clip", 1.0))
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            step += 1
            if bar is not None:
                bar.update(1)
                if step % 25 == 0: bar.set_postfix(ce=f"{float(run) / max(1, nrun):.3f}")
        if bar is not None: bar.close()
        PROGRESS["done"] += len(train_encs)
        rec = dict(epoch=ep + 1, train_ce=float(run) / max(1, nrun), secs=time.time() - t0)
        if val_encs and ep + 1 >= cfg.get("eval_from", 1):
            sc, _, _ = evaluate(model, val_encs, cfg["W"], cfg["stride"], bs=max(2, bs * 2), double=cfg.get("double", False),
                                pad_id=cfg.get("pad_id", 0), sep_id=cfg.get("sep_id", 1), device=device)
            rec.update(val_macro_F1=sc["macro_F1"], val_micro_F1=sc["micro_F1"])
            if sc["macro_F1"] > best:
                best, best_ep, bad = sc["macro_F1"], ep + 1, 0
                best_state = _tstate(model)
            else:
                bad += 1
        if swa_last and ep + 1 > cfg["epochs"] - swa_last:       # running average of the trainable weights over the last epochs
            cur = _tstate(model)
            if avg_state is None: avg_state, avg_n = {k: v.float() for k, v in cur.items()}, 1
            else:
                avg_n += 1
                for k, v in cur.items(): avg_state[k] += (v.float() - avg_state[k]) / avg_n
        hist.append(rec)
        eta_run = (time.time() - t0) * (cfg["epochs"] - ep - 1)
        log("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()) + f"  | this run: epoch {ep + 1}/{cfg['epochs']}, ETA {_hms(eta_run)}  " + progress_line())
        if (ep + 1) in snaps and cfg.get("snapshot_fn"):
            cfg["snapshot_fn"](ep + 1, model)
        if ckpt and ep + 1 < cfg["epochs"] and time.time() - t_save >= save_every:     # periodic save (default every 30 min)
            torch.save(dict(state=_tstate(model), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step, ep=ep + 1, best=best, best_ep=best_ep,
                            bad=bad, hist=hist, best_state=best_state, avg_state=avg_state, avg_n=avg_n), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt); t_save = time.time(); log(f"  [saved resumable checkpoint after epoch {ep + 1}]")
        if val_encs and cfg.get("select", "best") == "best" and patience > 0 and bad >= patience:
            log(f"early stop (no improvement for {bad} evaluations)"); break
    last_state = _tstate(model)
    if not val_encs or cfg.get("select", "best") == "last" or best_state is None:     # 'last' = keep the final-epoch weights (no selection on the validation set)
        best_state, best_ep = last_state, len(hist)
    if cfg.get("return_last"):
        avg_out = {k: v.to(last_state[k].dtype) if last_state[k].is_floating_point() else last_state[k] for k, v in avg_state.items()} if avg_state else None
        return hist, best_ep, best_state, {"last": last_state, "avg": avg_out}
    return hist, best_ep, best_state


def _trainable_key(model, k):
    sd_params = dict(model.named_parameters())
    return (k in sd_params and sd_params[k].requires_grad)


def load_best(model, state):
    miss = model.load_state_dict(state, strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys


# ----------------------------------------------------------------------------- submission
def write_submission(pred, test_docs, path_zip, with_text=False):
    """pred: {doc_id: [(s,e,label)]}.  Validates ids/labels/offsets and writes prediction.json at the zip root."""
    assert set(pred) == set(test_docs), f"id mismatch: missing {len(set(test_docs)-set(pred))}, extra {len(set(pred)-set(test_docs))}"
    out = {}
    for k, sp in pred.items():
        n = len(test_docs[k]["text"]); rows = []
        for s, e, l in sorted(sp):
            assert isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= n and l in LABELS, (k, s, e, l)
            rows.append([s, e, l, test_docs[k]["text"][s:e]] if with_text else [s, e, l])
        out[k] = rows
    os.makedirs(os.path.dirname(path_zip) or ".", exist_ok=True)
    with zipfile.ZipFile(path_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(out))
    n_ent = sum(len(v) for v in out.values())
    print(f"wrote {path_zip}: {len(out)} docs, {n_ent} entities")
    return out


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- error analysis
def error_analysis(gold, pred):
    """Splits every mistake into: right label + wrong boundary ('boundary'), same span wrong label ('label'),
    overlapping but both wrong ('both'), gold with nothing overlapping ('missed'), predictions overlapping nothing
    ('spurious').  Counts per gold/pred label so you can see where macro-F1 is lost."""
    from collections import Counter
    cnt = Counter(); by = {l: Counter() for l in LABELS}
    for d in gold:
        g = [(int(a), int(b), l) for a, b, l, *_ in gold[d]]
        p = [(int(a), int(b), l) for a, b, l, *_ in pred.get(d, [])]
        gs, ps = set(g), set(p)
        for (s, e, l) in g:
            if (s, e, l) in ps: by[l]["correct"] += 1; continue
            ov = [q for q in p if q[0] < e and s < q[1]]
            if not ov: kind = "missed"
            elif any(q[0] == s and q[1] == e for q in ov): kind = "label"
            elif any(q[2] == l for q in ov): kind = "boundary"
            else: kind = "both"
            by[l][kind] += 1; cnt[kind] += 1
        for (s, e, l) in p:
            if (s, e, l) in gs: continue
            if not any(q[0] < e and s < q[1] for q in g):
                by[l]["spurious"] += 1; cnt["spurious"] += 1
    return cnt, by


def print_errors(cnt, by):
    print("error types:", dict(cnt))
    print("%-10s %8s %8s %8s %8s %8s %9s" % ("gold label", "correct", "boundary", "label", "both", "missed", "spurious*"))
    for l in LABELS:
        b = by[l]
        print("%-10s %8d %8d %8d %8d %8d %9d" % (l, b["correct"], b["boundary"], b["label"], b["both"], b["missed"], b["spurious"]))
    print("(*spurious = predicted entities of that label that overlap no gold entity)")


def save_probs(path, encs, probs):
    np.savez_compressed(path, ids=np.array([e.id for e in encs]), **{f"p_{e.id}": p.astype(np.float16) for e, p in zip(encs, probs)})


# ----------------------------------------------------------------------------- automatic download of the Phase-2 files
def ensure_phase2_data(repo="Exploration-Lab/CS-781-Capstone", dest="/kaggle/working/phase2_data"):
    """If the Phase-2 files are not already attached under /kaggle/input, download them from the (gated) Hugging Face dataset.
    Needs: Internet ON, you accepted the dataset terms on the website, and a token in the Kaggle secret HF_TOKEN
    (or the HF_TOKEN environment variable).  Files are found by NAME, wherever they sit in the repo."""
    names = ["fold1-text.json", "fold1-gold.json", "fold2-text.json", "fold2-gold.json", "labels.txt", "fold3-text.json"]
    if all(find_file(n) for n in names[:5]):
        print("Phase-2 files found locally:", os.path.dirname(find_file("fold1-text.json")))
        return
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
    for n in names:
        c = [f for f in files if f == n or f.endswith("/" + n)]
        pref = [f for f in c if any(k in f.lower() for k in ("ner", "phase_2", "phase2"))]
        c = pref or c
        if not c:
            if n == "fold3-text.json":
                print("  (fold3-text.json not found in the repo - test predictions will be skipped)"); continue
            raise RuntimeError(f"{n} not found in {repo}. Files look like: {files[:15]}")
        if len(c) > 1:
            print(f"  note: {n} appears {len(c)} times {c[:4]}; using {sorted(c, key=len)[0]}")
        p = hf_hub_download(repo, sorted(c, key=len)[0], repo_type="dataset", local_dir=dest)
        print("  downloaded", n, "->", p)


def predict_probs_multi(model, encs, W, strides, **kw):
    """Test-time augmentation: average the word probabilities obtained with several window overlaps (different window alignments)."""
    acc = None
    for st in strides:
        p = predict_probs(model, encs, W, st, **kw)
        acc = p if acc is None else [a + b for a, b in zip(acc, p)]
    return [a / len(strides) for a in acc]


def make_folds(docs, k, seed=0, tries=3000):
    """Document-level k folds that keep rare labels spread out: random search minimising the spread of every label's entity count across folds."""
    ids = sorted(docs)
    cnt = {i: np.array([sum(1 for s in docs[i]["spans"] if s[2] == l) for l in LABELS], dtype=np.float64) for i in ids}
    tot = sum(cnt.values()) + 1
    rng = random.Random(seed)
    best, bs = None, 1e18
    for _ in range(tries):
        order = ids[:]; rng.shuffle(order)
        folds = [order[j::k] for j in range(k)]
        c = np.array([sum(cnt[i] for i in f) for f in folds]) / tot          # [k, labels] share of each label in each fold
        score = float(((c - 1.0 / k) ** 2).sum(0).max() + 0.2 * ((c - 1.0 / k) ** 2).sum())
        if score < bs: best, bs = folds, score
    return [sorted(f) for f in best]