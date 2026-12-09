import os, re, json, glob, math, time, random, zipfile, subprocess, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

REPO = "Exploration-Lab/CS-781-Capstone"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AB = r"\b(?:No|Nos|v|vs|Sec|Art|Dr|Mr|Mrs|Ms|Smt|Shri|Ltd|Pvt|Co|St|Hon|Rs|Cr|Crl|Ors|Anr|Addl|Dy|Ch|Vol|Para|Cl|Ex|Rev|viz|cf)\."
DEFAULT = dict(src=112, gen=80, align_min=0.25, sel_min=0.15, max_pairs=150000, dev_docs=120, lr=3e-4, lr_cond=1e-3, wd=0.01, warm=100, eval=500, bs=32, gbs=128, minlen=6, nbl=3,
               maxw=400, slack=1.4, seed=0, smoke=0, out="/kaggle/working", r=16, alpha=32, adapter_r=64, epochs=3, hours=5.0, teacher="", dump_teacher=0, resume=False, fast=False,
               mmrs=(0.3, 0.5, 0.7), decodes=((0.0, 1.2), (2.0, 1.2), (4.0, 1.2), (3.0, 1.0)), ths=(0.0, 0.2, 0.3, 0.4, 0.5), stricts=(0, 1), keep_test=2, cons_c=(0.5, 2.0), cons_ths=(0.0, 0.2, 0.4))


def pick(path, pats):
    if path and os.path.exists(path):
        print("using", path); return path
    for p in pats:
        h = sorted(x for x in glob.glob("/kaggle/input/**/" + p, recursive=True) if os.path.isfile(x) and "trainable" not in x and "resume" not in x)
        if h:
            print("auto-selected", h[0], "| other matches:", h[1:4]); return h[0]
    raise FileNotFoundError(f"set the path variable; files seen: {[x for x in glob.glob('/kaggle/input/**/*', recursive=True) if os.path.isfile(x)][:60]}")


def find(name, keys=("phase_6", "phase6", "summ")):
    h = [x for r in ("/kaggle/input", "/kaggle/working", ".") for x in glob.glob(f"{r}/**/{name}", recursive=True) if any(k in x.lower() for k in keys)]
    return min(h, key=len) if h else None


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [{**v, "id": v.get("id", k)} if isinstance(v, dict) else {"id": k, "document": v} for k, v in raw.items()]
    g = lambda r, ks: next((r[k] for k in ks if r.get(k) is not None), "")
    fix = lambda t: re.sub(r"\s+", " ", " ".join(map(str, t)) if isinstance(t, list) else str(t)).strip()
    print("fields of the first record:", list(raw[0].keys()), flush=True)
    return [dict(id=r.get("id"), doc=fix(g(r, ("document", "text", "judgment", "case_text"))), sum=fix(g(r, ("summary", "reference", "headnote", "abstract")))) for r in raw]


def get_data(dest="/kaggle/working/phase6_data"):
    p = {n: find(n) for n in ("train.json", "test.json")}
    if not all(p.values()):
        from huggingface_hub import HfApi, hf_hub_download, login
        try:
            from kaggle_secrets import UserSecretsClient
            login(token=UserSecretsClient().get_secret("HF_TOKEN"))
        except Exception:
            login(token=os.environ.get("HF_TOKEN"))
        fs = HfApi().list_repo_files(REPO, repo_type="dataset")
        for n in p:
            c = [f for f in fs if f.lower().endswith("/" + n) and ("phase_6" in f.lower() or "summ" in f.lower())]
            assert c, f"{n} not found; files: {fs[:20]}"
            p[n] = hf_hub_download(REPO, min(c, key=len), repo_type="dataset", local_dir=dest)
    return load(p["train.json"]), load(p["test.json"])


def sents(t):
    t = re.sub(AB, lambda m: m.group()[:-1] + "\x00", t, flags=re.I)
    t = re.sub(r"\b([A-Z])\.", "\\1\x00", t)
    t = re.sub(r"(\d)\.(?=\d)", "\\1\x00", t)
    return [p.replace("\x00", ".").strip() for p in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", t) if len(p.split()) >= 3]


CUE = re.compile(r"\b(held|hold|court|appeal|appellant|respondent|dismiss\w*|allowed|contend\w*|submit\w*|petition\w*|judgment|order|section|act|rule|article|decree|tribunal|assessee|conclu\w+|therefore|accordingly)\b", re.I)


def feats(S, X):
    n = len(S); c = np.asarray(X.mean(0)).ravel(); c = c / (np.linalg.norm(c) + 1e-9); i = np.arange(n)
    return np.c_[X @ c, i / n, np.minimum(i, 40), np.minimum(n - 1 - i, 40), [math.log1p(len(s.split())) for s in S], [sum(ch.isdigit() for ch in s) / len(s) for s in S], np.asarray(X.sum(1)).ravel()]


def feats2(S, X):
    n = len(S); G = (X @ X.T).toarray(); np.fill_diagonal(G, 0); c = np.asarray(X.mean(0)).ravel(); c = c / (np.linalg.norm(c) + 1e-9); cs = X @ c
    f3 = np.asarray(X[:3].mean(0)).ravel(); f3 = f3 / (np.linalg.norm(f3) + 1e-9); wc = np.array([len(s.split()) for s in S], float)
    return np.c_[feats(S, X), G.mean(1), G.max(1) if n > 1 else np.zeros(n), np.argsort(np.argsort(cs)) / max(n - 1, 1), wc, wc / (wc.mean() + 1e-9), [sum(ch.isupper() for ch in s) / len(s) for s in S],
                 [len(CUE.findall(s)) for s in S], [s.count('"') + s.count("'") for s in S], np.full(n, math.log(n)), X @ f3]


class Sel:
    def __init__(self, kind, model):
        self.kind, self.m = kind, model

    def score(self, f):
        return self.m.predict(f)[:] if self.kind == "reg" else self.m.predict_proba(f[:, :7] if self.kind == "v1" else f)[:, 1]


def prepare(tr, te, cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
    random.Random(0).shuffle(tr)
    nd = min(cfg["dev_docs"], max(8, len(tr) // 30)); dv, tr = tr[:nd], tr[nd:]
    for d in tr + dv + te:
        d["S"], d["R"] = sents(d["doc"]), sents(d["sum"]) if d["sum"] else []
    txt = [s for d in random.Random(1).sample(tr, min(len(tr), 3000)) for s in d["S"] + d["R"]]
    tv = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_features=80000).fit(txt)
    Fm, Lb, Ys, nm = [], [], [], []
    for k, d in enumerate(tr + dv):
        d["P"], d["P0"] = [], []
        if not d["S"] or not d["R"]:
            continue
        X = tv.transform(d["S"]); sim = (tv.transform(d["R"]) @ X.T).toarray(); b = sim.argmax(1)
        d["P"] = [(j, int(b[j])) for j in range(len(b)) if sim[j, b[j]] >= cfg["align_min"]]
        d["P0"] = [(j, int(b[j])) for j in range(len(b)) if sim[j, b[j]] >= cfg["sel_min"]]
        if k < len(tr):
            y = np.zeros(len(d["S"])); y[[i for _, i in d["P0"]]] = 1
            Fm.append(feats2(d["S"], X)); Lb.append(y); Ys.append(sim.max(0)); nm.append((len(d["S"]), len(d["R"])))
    F2, y, ys = np.vstack(Fm), np.concatenate(Lb), np.concatenate(Ys)
    sels = {"v1": Sel("v1", HC(max_iter=100, max_depth=6, random_state=0).fit(F2[:, :7], y)), "cls": Sel("cls", HC(max_iter=150, max_depth=6, random_state=0).fit(F2, y)),
            "reg": Sel("reg", HR(max_iter=150, max_depth=6, random_state=0).fit(F2, ys))}
    kfit = np.polyfit(np.log([n for n, _ in nm]), np.log([m for _, m in nm]), 1)
    words = lambda L, f: np.percentile([len(f(d).split()) for d in L], [50, 90]).astype(int).tolist()
    st = dict(train_docs=len(tr), dev_docs=len(dv), test_docs=len(te), doc_words_p50_p90=words(tr, lambda d: d["doc"]), summary_words_p50_p90=words(tr, lambda d: d["sum"]),
              doc_sents_p50=int(np.median([n for n, _ in nm])), summary_sents_p50=int(np.median([m for _, m in nm])), aligned_pairs=sum(len(d["P"]) for d in tr), selector_pos_rate=float(y.mean()))
    print(st, flush=True)
    mk = lambda L: [(d["S"][i], d["R"][j], f'{d["id"]}|{j}') for d in L for j, i in d["P"]]
    pr, dp = mk(tr), mk(dv); random.Random(2).shuffle(pr)
    return tr, dv, te, tv, sels, kfit, pr[:cfg["max_pairs"]], dp, st


def scores(d, tv, sel):
    if "_f" not in d:
        X = tv.transform(d["S"]); d["_f"] = feats2(d["S"], X); G = (X @ X.T).toarray(); d["_G"] = G; d["_sc"] = {}
    if sel.kind not in d["_sc"]:
        d["_sc"][sel.kind] = sel.score(d["_f"])
    return d["_sc"][sel.kind]


def rank(d, tv, sel, budget, lam, k=None):
    if not d["S"]:
        return []
    sc = scores(d, tv, sel); G = d["_G"]; wc = [len(s.split()) for s in d["S"]]; n = len(sc); out, red, used, taken = [], np.zeros(n), 0, np.zeros(n, bool)
    while len(out) < n and ((len(out) < k) if k is not None else (used < budget)):
        i = int(np.where(taken, -9e9, sc - lam * red).argmax()); taken[i] = True; out.append(i); red = np.maximum(red, G[i]); used += wc[i]
    return out


def enc(tok, pairs, S, T):
    global _T
    _T = tok
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(4) as p:
            a = p.map(_enc1, [x[0] for x in pairs], chunksize=512); b = p.map(_enc1, [x[1] for x in pairs], chunksize=512)
    except Exception:
        a, b = [tok.encode(x[0]) for x in pairs], [tok.encode(x[1]) for x in pairs]
    ok = [r for r, v in enumerate(b) if 0 < len(v) <= T]; L = S + 1 + T + 1; X = np.full((len(ok), L), tok.pad_id, np.int64); M = np.zeros((len(ok), L), bool)
    for o, r in enumerate(ok):
        u, v = a[r][:S], b[r] + [tok.eos_id]
        X[o, S - len(u):S], X[o, S], X[o, S + 1:S + 1 + len(v)], M[o, S + 1:S + 1 + len(v)] = u, tok.eos_id, v, True
    return X, M, ok


_T = None


def _enc1(s):
    return _T.encode(s)


class LoRMALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.out_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y0 = F.linear(x, self.base.weight.to(x.dtype))
        y = y0 + self.s * F.linear(F.linear(y0, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y if self.base.bias is None else y + self.base.bias.to(x.dtype)


class Adapter(nn.Module):
    def __init__(self, blk, d, r):
        super().__init__()
        self.blk, self.down, self.up = blk, nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        x = self.blk(x)
        return x + self.up(F.gelu(self.down(x)))


def adapt(bb, tech, cfg):
    lm = bb.model
    if tech in ("lorma", "adapter"):
        for p in lm.parameters():
            p.requires_grad_(False)
    if tech == "lorma":
        for n in bb.linear_names():
            par = lm; *pa, leaf = n.split(".")
            for q in pa:
                par = getattr(par, q)
            setattr(par, leaf, LoRMALinear(getattr(par, leaf), cfg["r"], cfg["alpha"]))
    if tech == "adapter":
        for i, b in enumerate(lm.blocks):
            if type(b).__name__ == "FeedForward":
                lm.blocks[i] = Adapter(b, bb.d_model, cfg["adapter_r"])
        for p in lm.norm_f.parameters():
            p.requires_grad_(True)
    return lm


class Cond(nn.Module):
    def __init__(self, lm):
        super().__init__()
        W = (lm.tok_emb if hasattr(lm, "tok_emb") else lm.embed.tok).weight
        self.W, self.add, d = [W], None, W.size(1)
        self.proj = nn.Linear(d, d); nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        (lm.tok_emb if hasattr(lm, "tok_emb") else lm.embed).register_forward_hook(lambda m, i, o: o if self.add is None else o + self.add.to(o.dtype))

    def set(self, src, pad):
        m = (src != pad).float()[..., None]
        self.add = self.proj(((self.W[0][src] * m).sum(1) / m.sum(1).clamp(min=1)).to(self.proj.weight.dtype))[:, None]


def fwd(lm, x):
    o = lm(x)
    return o[0] if isinstance(o, tuple) else o


def tstate(lm, cond):
    d = {k: v.detach().cpu().clone() for k, v in lm.named_parameters() if v.requires_grad}
    d.update({"cond." + k: v.detach().cpu().clone() for k, v in cond.proj.state_dict().items()})
    return d


def load_t(lm, cond, d):
    lm.load_state_dict({k: v for k, v in d.items() if not k.startswith("cond.")}, strict=False)
    cond.proj.load_state_dict({k[5:]: v for k, v in d.items() if k.startswith("cond.")})


def train(lm, cond, tok, tr, dp, cfg, name):
    if cfg["epochs"] <= 0:
        return [], 0.0
    S, T = cfg["src"], cfg["gen"]; X, M, ok = enc(tok, tr, S, T); Xd, Md, _ = enc(tok, dp[:600], S, T); print(f"{len(ok)}/{len(tr)} training pairs kept (targets longer than {T} tokens are dropped, not cut)", flush=True)
    ps, pc = [p for p in lm.parameters() if p.requires_grad], list(cond.proj.parameters())
    opt = torch.optim.AdamW([dict(params=ps, lr=cfg["lr"]), dict(params=pc, lr=cfg["lr_cond"])], weight_decay=cfg["wd"]); base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    def loss_of(x, m):
        x, m = x.to(DEV), m.to(DEV)[:, 1:].reshape(-1); cond.set(x[:, :S], tok.pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            lg = fwd(lm, x[:, :-1])
        return F.cross_entropy(lg.float().reshape(-1, lg.size(-1))[m], x[:, 1:].reshape(-1)[m])

    @torch.no_grad()
    def nll():
        lm.eval(); v = np.mean([float(loss_of(torch.from_numpy(Xd[i:i + 64]), torch.from_numpy(Md[i:i + 64]))) for i in range(0, len(Xd), 64)]); lm.train(); return v

    sk = glob.glob(f"/kaggle/input/**/{name}_best_trainable.pt", recursive=True)
    if sk and cfg["resume"]:
        load_t(lm, cond, torch.load(sk[0], map_location="cpu")); print("resumed from", sk[0])
    rng, step, t0, hist = np.random.default_rng(cfg["seed"]), 0, time.time(), []
    total, best, bst = cfg["epochs"] * len(X) // cfg["bs"], 1e9, None
    print(f"{len(X)} training pairs, {len(ps)} trainable tensors ({sum(p.numel() for p in ps) / 1e6:.1f}M) + conditioner, {total} steps planned", flush=True)
    lm.train()
    while step < total:
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // cfg["bs"])):
            if step == 25:
                total = min(total, int(cfg["hours"] * 3600 / ((time.time() - t0) / 25)))
            if step >= total:
                break
            f = min(1, (step + 1) / cfg["warm"]) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / total)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * f
            loss = loss_of(torch.from_numpy(X[b]), torch.from_numpy(M[b]))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(ps + pc, 1.0); scaler.step(opt); scaler.update(); step += 1
            if step % cfg["eval"] == 0 or step == total:
                v = nll(); hist.append((step, float(loss), v)); print(f"step {step}/{total} train {float(loss):.3f} dev-pair NLL {v:.4f} | {(time.time() - t0) / 60:.0f} min", flush=True)
                if v < best:
                    best, bst = v, tstate(lm, cond); torch.save(bst, f"{cfg['out']}/{name}_best_trainable.pt")
    if bst is None:
        bst = tstate(lm, cond)
    load_t(lm, cond, bst); return hist, time.time() - t0


@torch.no_grad()
def generate(lm, cond, tok, srcs, cfg, lam=0.0, rep=1.2):
    S, T, bs, pad, eos, nbl = cfg["src"], cfg["gen"], cfg["gbs"], tok.pad_id, tok.eos_id, cfg["nbl"]; cached = hasattr(lm, "tok_emb"); lm.eval(); out = []
    for i in range(0, len(srcs), bs):
        ch = srcs[i:i + bs]; B = len(ch); x = torch.full((B, S + 1), pad, dtype=torch.long); x[:, S] = eos
        for r, s in enumerate(ch):
            a = tok.encode(s)[:S]
            if a:
                x[r, S - len(a):S] = torch.tensor(a)
        x = x.to(DEV); cond.set(x[:, :S], pad); gen, kv, cur, done, seen, mask = [], None, x, torch.zeros(B, dtype=torch.bool, device=DEV), None, None
        hist, ng = [[] for _ in range(B)], [dict() for _ in range(B)]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            for t in range(T):
                if cached:
                    lg, kv = lm(cur, kv_cache=kv, pos_offset=0 if t == 0 else S + t)
                else:
                    lg = fwd(lm, torch.cat([x] + [g[:, None] for g in gen], 1))
                l = lg[:, -1].float()
                if seen is None:
                    seen = torch.zeros_like(l, dtype=torch.bool); mask = torch.zeros_like(l, dtype=torch.bool); mask.scatter_(1, x[:, :S], True); mask[:, pad] = False; mask[:, eos] = False
                if rep != 1.0:
                    l = torch.where(seen, torch.where(l > 0, l / rep, l * rep), l)
                if lam:
                    l = l + lam * mask
                l[:, pad] = -1e9
                if t < cfg["minlen"]:
                    l[:, eos] = -1e9
                if nbl:
                    for r in range(B):
                        if len(hist[r]) >= nbl - 1:
                            bn = ng[r].get(tuple(hist[r][len(hist[r]) - nbl + 1:]))
                            if bn:
                                l[r, list(bn)] = -1e9
                nx = l.argmax(-1); seen[torch.arange(B, device=DEV), nx] = True; gen.append(nx); done |= nx == eos; cur = nx[:, None]
                if nbl:
                    for r, v in enumerate(nx.tolist()):
                        hist[r].append(v)
                        if len(hist[r]) >= nbl:
                            ng[r].setdefault(tuple(hist[r][-nbl:-1]), set()).add(v)
                if done.all():
                    break
        for row in torch.stack(gen, 1).tolist():
            out.append((tok.decode(row[:row.index(eos)] if eos in row else row).strip(), eos in row))
    return out


def gen_docs(lm, cond, tok, docs, cfg, lam, rep):
    flat = [d["S"][i] for d in docs for i in d["rk"]]; it = iter(generate(lm, cond, tok, flat, cfg, lam, rep)); key = (lam, rep)
    for d in docs:
        g, f = {}, {}
        for i in d["rk"]:
            g[i], f[i] = next(it)
        d.setdefault("G", {})[key], d.setdefault("F", {})[key] = g, f


def tokf1(h, r):
    f = []
    for a, b in zip(h, r):
        a, b = Counter(a.lower().split()), Counter(b.lower().split()); o = sum((a & b).values())
        f.append(2 * o / max(1, sum(a.values()) + sum(b.values())))
    return float(np.mean(f))


def assemble(d, cfg, key=None, th=0.0, strict=0, mode="position", cand=None, fin=None):
    out, seen, used, chosen, rep = [], set(), 0, [], 0
    G = cand if cand is not None else (d["G"][key] if key is not None else None); Fn = fin if fin is not None else (d["F"][key] if key is not None else None)
    for i in d["rk"]:
        src = d["S"][i]; g = src
        if G is not None:
            g = G[i]; w = g.split()
            if len(w) < 4 or len(set(w)) < 0.4 * len(w) or tokf1([g], [src]) < th or (strict and not Fn[i]):
                g = src
        k = re.sub(r"\W+", "", g.lower())[:80]; n = len(g.split())
        if k in seen:
            continue
        if used + n > cfg["maxw"]:
            if used >= 0.97 * cfg["maxw"]:
                break
            continue
        seen.add(k); used += n; chosen.append((i, g)); rep += g != src
    if mode == "position":
        chosen.sort(key=lambda t: t[0])
    return (" ".join(g for _, g in chosen) or d["doc"][:1500]), rep, len(chosen)


_SC = None


def metric(h, r):
    global _SC
    if _SC is None:
        try:
            try:
                from bert_score import BERTScorer
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bert_score"]); from bert_score import BERTScorer
            _SC = BERTScorer(lang="en", batch_size=16)
        except Exception as e:
            print("!!! BERTScore unavailable (", str(e)[:100], ") - token-F1 used: turn Internet on for a real score", flush=True); _SC = False
    return (float(_SC.score(h, r)[2].mean()), "BERTScore-F1") if _SC else (tokf1(h, r), "token-F1")


def write_zip(path, preds):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(preds))
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["prediction.json"]


def f1(a, b):
    return tokf1([a], [b])


def valid(t):
    w = t.split()
    return len(w) >= 4 and len(set(w)) >= 0.4 * len(w)


def consensus(src, cs, c):
    ok = [x for x in cs if valid(x[0])]; pool = [(x[0], x[1], j, False) for j, x in enumerate(ok)] + [(src, True, -1, True)]; best, bs = None, -1e9
    for t, f, j, is_src in pool:
        v = sum(w * f1(t, u) for l, (u, _, w) in enumerate(ok) if l != j) + c * (1.0 if is_src else f1(t, src))
        if v > bs:
            best, bs = (t, f), v
    return best


def cons_build(docs, dks, c):
    out = []
    for d in docs:
        g, f = {}, {}
        for i in d["rk"]:
            g[i], f[i] = consensus(d["S"][i], [(d["G"][k][i], d["F"][k][i], 1.0) for k in dks], c)
        out.append((g, f))
    return out


def part(k, docs, cfg, dks):
    if k[0][0] == "cons":
        return cons_build(docs, dks, k[0][1])
    return [(d["G"][k[0]], d["F"][k[0]]) for d in docs]


def choose_selection(dv, te, tv, sels, kfit, cfg, refs):
    W = cfg["maxw"]; bud = cfg["slack"] * W; res = {}

    def ev(tag, texts):
        res[tag], mn = metric(texts, refs); print(f"dev {mn} | extractive copy only | {tag}: {res[tag]:.4f}", flush=True)

    for d in dv:
        n = len(d["S"]); K = int(np.clip(round(math.exp(kfit[1] + kfit[0] * math.log(max(n, 1)))), 3, 45))
        d["rk"] = rank(d, tv, sels["v1"], 0, 0.5, k=math.ceil(K))
    ev("previous method (fixed sentence count, document order, first 400 words)", [" ".join(" ".join(d["S"][i] for i in sorted(d["rk"])).split()[:W]) or d["doc"][:1500] for d in dv])
    orc = [sorted({i for _, i in d["P0"]}) for d in dv]
    ev("oracle ceiling (sentences really aligned to the reference)", [" ".join(" ".join(d["S"][i] for i in o).split()[:W]) or d["doc"][:1500] for d, o in zip(dv, orc)])

    def run_cfg(kind, mmr, mode):
        for d in dv:
            d["rk"] = rank(d, tv, sels[kind], bud, mmr)
        ev(f"selector {kind} | mmr {mmr} | order {mode}", [assemble(d, cfg, mode=mode)[0] for d in dv]); return res[f"selector {kind} | mmr {mmr} | order {mode}"]

    best = (run_cfg("v1", 0.5, "position"), "v1", 0.5, "position")
    for kind in ("cls", "reg"):
        s = run_cfg(kind, 0.5, "position"); best = max(best, (s, kind, 0.5, "position"))
    for m in cfg["mmrs"]:
        if m != 0.5:
            s = run_cfg(best[1], m, best[3]); best = max(best, (s, best[1], m, best[3]))
    s = run_cfg(best[1], best[2], "rank"); best = max(best, (s, best[1], best[2], "rank"))
    print(f"chosen selection: selector {best[1]} | mmr {best[2]} | order {best[3]} | dev copy-only {best[0]:.4f}", flush=True)
    for d in dv + te:
        d["rk"] = rank(d, tv, sels[best[1]], bud, best[2])
    return dict(selector=best[1], mmr=best[2], mode=best[3], copy_only_dev=best[0], all=res)


def run(name, A, ckpt, tokf, tech, cfg):
    cfg = {**DEFAULT, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); torch.manual_seed(cfg["seed"]); T0 = time.time()
    if cfg["fast"]:
        cfg.update(src=64, gen=48, epochs=0, align_min=0.15, teacher="", dump_teacher=0)
    tr, te = get_data()
    if cfg["smoke"]:
        tr, te = tr[:cfg["smoke"]], te[:6]; cfg.update(epochs=1 if cfg["epochs"] else 0, max_pairs=500, dev_docs=8, eval=10)
    tr, dv, te, tv, sels, kfit, pairs, dpairs, st = prepare(tr, te, cfg); refs = [d["sum"] for d in dv]
    sel = choose_selection(dv, te, tv, sels, kfit, cfg, refs)
    tp = glob.glob(f"/kaggle/input/**/{cfg['teacher']}", recursive=True) if cfg["teacher"] else []
    if tp:
        t = json.load(open(tp[0])); extra = [(s, t[k], k) for s, _, k in pairs if k in t]; pairs += extra; print(f"knowledge distillation: {len(extra)} teacher-written targets added to {len(pairs) - len(extra)} reference targets", flush=True)
    tok = A.load_tokenizer(tokf); bb = A.load_backbone(ckpt, device="cpu"); lm = adapt(bb, tech, cfg); cond = Cond(lm); lm.to(DEV); cond.to(DEV)
    assert cfg["src"] + cfg["gen"] + 2 <= getattr(bb, "max_len", 10 ** 9), f"src+gen+2 exceeds the model max_len {bb.max_len}"
    ntr = sum(p.numel() for p in lm.parameters() if p.requires_grad); nall = sum(p.numel() for p in lm.parameters())
    if cfg["epochs"] <= 0:
        sk = sorted(x for x in glob.glob(f"/kaggle/input/**/{name}_best_trainable.pt", recursive=True)) or sorted(glob.glob(f"{out}/{name}_best_trainable.pt"))
        assert sk, f"fast mode needs {name}_best_trainable.pt from a previous run in /kaggle/input"
        sd = torch.load(sk[0], map_location="cpu"); r = lm.load_state_dict({k: v for k, v in sd.items() if not k.startswith("cond.")}, strict=False); assert not r.unexpected_keys
        cond.proj.load_state_dict({k[5:]: v.float() for k, v in sd.items() if k.startswith("cond.")}); print("loaded trained weights from", sk[0], flush=True)
    hist, tsec = train(lm, cond, tok, pairs, dpairs, cfg, name)
    t1 = time.time(); res = {}
    for dk in cfg["decodes"]:
        gen_docs(lm, cond, tok, dv, cfg, *dk)
        for th in cfg["ths"]:
            for sc in cfg["stricts"]:
                r = [assemble(d, cfg, dk, th, sc, sel["mode"]) for d in dv]; res[(dk, th, sc)], mn = metric([x[0] for x in r], refs)
                print(f"dev {mn} | copy-bias {dk[0]} rep {dk[1]} | min overlap {th} | strict {sc}: {res[(dk, th, sc)]:.4f} | model-written share {sum(x[1] for x in r) / max(1, sum(x[2] for x in r)):.2f}", flush=True)
    dks = list(cfg["decodes"])
    for c in cfg["cons_c"]:
        for th in cfg["cons_ths"]:
            for sc in cfg["stricts"]:
                kk = (("cons", c), th, sc); r = [assemble(d, cfg, th=th, strict=sc, mode=sel["mode"], cand=g, fin=f) for d, (g, f) in zip(dv, cons_build(dv, dks, c))]
                res[kk], mn = metric([x[0] for x in r], refs); print(f"dev {mn} | consensus of the {len(dks)} decodings + source, weight {c} | min overlap {th} | strict {sc}: {res[kk]:.4f} | model-written share {sum(x[1] for x in r) / max(1, sum(x[2] for x in r)):.2f}", flush=True)
    top = sorted(res, key=res.get, reverse=True)[:3]; bestd = []
    for k in sorted(res, key=res.get, reverse=True):
        if k[0][0] != "cons" and k[0] not in bestd:
            bestd.append(k[0])
    need = dks if any(k[0][0] == "cons" for k in top) else list(dict.fromkeys([k[0] for k in top] + bestd[:cfg["keep_test"]]))
    print(f"best dev {mn} {res[top[0]]:.4f} | extractive copy-only with the same selection {sel['copy_only_dev']:.4f}", flush=True)
    for dk in need:
        gen_docs(lm, cond, tok, te, cfg, *dk)
    for k in top:
        dk, th, sc = k; tag = f"consensus{dk[1]}" if dk[0] == "cons" else f"bias{dk[0]}_rep{dk[1]}"
        write_zip(f"{out}/{name}_{tag}_overlap{th}_strict{sc}_dev{res[k]:.4f}_submission.zip", [{"id": d["id"], "summary": assemble(d, cfg, th=th, strict=sc, mode=sel["mode"], cand=g, fin=f)[0]} for d, (g, f) in zip(te, part(k, te, cfg, dks))])
    if cfg["dump_teacher"]:
        dk = next(k[0] for k in sorted(res, key=res.get, reverse=True) if k[0][0] != "cons"); sub = pairs[:cfg["dump_teacher"]]; g = generate(lm, cond, tok, [p[0] for p in sub], cfg, *dk)
        json.dump({p[2]: x for p, (x, fin) in zip(sub, g) if fin and len(x.split()) >= 4 and len(set(x.split())) >= 0.4 * len(x.split()) and tokf1([x], [p[0]]) >= 0.3}, open(f"{out}/p6_teacher_pairs.json", "w")); print("teacher-written targets saved:", len(g))
    dump = dict(name=name, maxw=cfg["maxw"], selection={k: v for k, v in sel.items() if k != "all"}, dev_ids=[d["id"] for d in dv], test_ids=[d["id"] for d in te], rk_dev={d["id"]: d["rk"] for d in dv}, rk_test={d["id"]: d["rk"] for d in te}, decodes={})
    for dk in cfg["decodes"]:
        bt = max(((k[1], k[2]) for k in res if k[0] == dk), key=lambda z: res[(dk,) + z]); e = dict(best_th=bt[0], best_strict=bt[1], dev_best=res[(dk,) + bt],
                                                                                                      dev={d["id"]: {str(i): [d["G"][dk][i], d["F"][dk][i]] for i in d["rk"]} for d in dv})
        if dk in need:
            e["test"] = {d["id"]: {str(i): [d["G"][dk][i], d["F"][dk][i]] for i in d["rk"]} for d in te}
        dump["decodes"][f"{dk[0]}|{dk[1]}"] = e
    json.dump(dump, open(f"{out}/{name}_gens.json", "w"))
    json.dump(dict(name=name, technique=tech, metric=mn, dev_by_setting={f"{k[0][0]}|{k[0][1]}|{k[1]}|{k[2]}": v for k, v in res.items()}, best_setting=[list(top[0][0]), top[0][1], top[0][2]], selection=sel, trainable=ntr, total=nall, params_M=nall / 1e6, train_seconds=tsec,
                   generate_seconds=time.time() - t1, history=hist, stats=st, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, tuple, bool))}), open(f"{out}/{name}_summary.json", "w"), indent=1, default=str)
    zp = f"{out}/{name}_ALL_outputs.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(f"{out}/*")):
            if os.path.isfile(f) and not f.endswith("_ALL_outputs.zip"):
                z.write(f, os.path.basename(f))
    print(zp, f"{os.path.getsize(zp) / 1e6:.1f} MB | total {(time.time() - T0) / 3600:.2f} h")
