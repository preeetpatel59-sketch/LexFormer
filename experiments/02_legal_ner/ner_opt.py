"""Long-run engine for notebooks 1-5: >= 30 epochs without early stopping, a resumable save every 30 minutes, weights kept three ways
(best epoch on the hold-out / final epoch / average of the last epochs), several seeds trained on ALL labelled documents, and one submission
file per (weights x decoding variant) with the combination in its name.  Everything lives in OUT/work and OUT/submissions; a new session can
continue from the previous session's output (RESUME_FROM)."""
import os, json, time, shutil, glob, gc, zipfile
import numpy as np, torch
import ner_core as C, ner_decode as D

WEIGHTS = ("best", "final", "avg")


class Work:
    def __init__(self, out, resume_from=None, save_every=1800, log=print):
        self.out = out; self.dir = os.path.join(out, "work"); os.makedirs(self.dir, exist_ok=True)
        os.makedirs(os.path.join(out, "submissions"), exist_ok=True)
        self.log, self.save_every = log, save_every
        if resume_from and os.path.isdir(resume_from):
            n = 0
            for root, dirs, files in os.walk(resume_from):
                if os.path.basename(root) == "work":
                    for f in files:
                        dst = os.path.join(self.dir, f)
                        if not os.path.exists(dst): shutil.copy(os.path.join(root, f), dst); n += 1
            log(f"restored {n} files from {resume_from}")
        self.sp = os.path.join(self.dir, "state.json")
        self.state = json.load(open(self.sp)) if os.path.exists(self.sp) else {}

    def p(self, name): return os.path.join(self.dir, name)
    def done(self, key): return key in self.state
    def put(self, key, val): self.state[key] = val; json.dump(self.state, open(self.sp + ".tmp", "w"), default=float); os.replace(self.sp + ".tmp", self.sp)


def plan(n_stage1, n_stage2, epochs, n_train_docs, n_all_docs):
    """tell the progress bar how much work the notebook will do (documents x epochs) so every epoch line shows overall % and ETA"""
    C.PROGRESS.update(total=float((n_stage1 * n_train_docs + n_stage2 * n_all_docs) * epochs), done=0.0, skipped=0.0, t0=None)


def free():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def autosave(out):
    """small outputs -> one zip (one-click download); model checkpoints stay out of it"""
    z = os.path.join(out, "all_outputs.zip"); tmp = z + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(out):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "phase2_data", ".cache")]
            for f in files:
                p = os.path.join(root, f)
                if f.endswith((".pt", ".pth", ".bin", ".tmp", ".pyc")) or f == "all_outputs.zip": continue
                zf.write(p, os.path.relpath(p, out))
    os.replace(tmp, z)


def predict(model, encs, cfg, device, strides=None):
    kw = dict(bs=max(2, cfg["bs"] * 2), double=cfg.get("double", False), pad_id=cfg.get("pad_id", 0), sep_id=cfg.get("sep_id", 1), device=device)
    strides = strides or [cfg["stride"]]
    return C.predict_probs_multi(model, encs, cfg["W"], strides, **kw) if len(strides) > 1 else C.predict_probs(model, encs, cfg["W"], strides[0], **kw)


def _states(model, best, ex):
    return {"best": best, "final": ex["last"], "avg": ex["avg"]}


def stage1(W, name, setup, cfg, encs, tr_ids, va_ids, test_encs, device, tta, swa_last=5, log=print, soft_encs=None, extra=None):
    """train on the train part with the hold-out scored every epoch; keep best / final / averaged weights; save their hold-out and test probabilities."""
    key = f"s1:{name}"
    if W.done(key):
        log(f"[{key}] already done"); C.PROGRESS["skipped"] += cfg["epochs"] * (len(tr_ids) + len(extra or [])); return W.state[key]
    t0 = time.time()
    C.CTX_TOKENS = cfg.get("ctx", 0)
    c = dict(cfg, return_last=True, swa_last=swa_last, patience=0, ckpt_path=W.p(f"ckpt_{name}_s1.pt"), save_every=W.save_every)
    model, groups, info = setup(); model.to(device)
    tr_n, all_n = C.count_params(model); log(f"[{name}] trainable {tr_n:,} of {all_n:,} parameters")
    hist, best_ep, best, ex = C.fit(model, [encs[k] for k in tr_ids] + list(extra or []), [encs[k] for k in va_ids], c, groups, device=device, log=log)
    vencs = [encs[k] for k in va_ids]; gold = {k: encs[k].spans for k in va_ids}
    res = dict(name=name, info=info, trainable_params=tr_n, total_params=all_n, history=hist, best_epoch=best_ep, holdout={}, secs=0)
    for wn, st in _states(model, best, ex).items():
        if st is None: continue
        C.load_best(model, st)
        pv = predict(model, vencs, c, device, tta)
        C.save_probs(W.p(f"{name}_{wn}_holdout_probs.npz"), vencs, pv)
        sc = C.strict_scores(gold, C.probs_to_spans(vencs, pv))
        res["holdout"][wn] = dict(macro_F1=sc["macro_F1"], macro_P=sc["macro_P"], macro_R=sc["macro_R"], micro_F1=sc["micro_F1"],
                                  per_label={l: sc["per_label"][l]["F1"] for l in C.LABELS})
        C.print_scores(sc, f"[{name}] HOLD-OUT with {wn.upper()} weights" + (f" (epoch {best_ep})" if wn == "best" else ""))
        if test_encs: C.save_probs(W.p(f"{name}_{wn}_dev_test_probs.npz"), test_encs, predict(model, test_encs, c, device, tta))
    if soft_encs:                                   # e.g. teacher probabilities for knowledge distillation (final weights)
        C.load_best(model, ex["last"]); ps = predict(model, soft_encs, c, device, None)
        C.save_probs(W.p(f"{name}_soft.npz"), soft_encs, ps)
    res["secs"] = time.time() - t0
    W.put(key, res); del model, groups, best, ex; free()
    if os.path.exists(c["ckpt_path"]): os.remove(c["ckpt_path"])
    autosave(W.out); return res


def stage2(W, name, setup, cfg, encs, all_ids, test_encs, seeds, epochs, best_ep, device, tta, swa_last=5, log=print, extra=None):
    """retrain on ALL labelled documents (one run per seed); test probabilities for best-epoch snapshot / final / averaged weights."""
    C.CTX_TOKENS = cfg.get("ctx", 0)
    for seed in seeds:
        key = f"s2:{name}:{seed}"
        if W.done(key):
            log(f"[{key}] already done"); C.PROGRESS["skipped"] += epochs * (len(all_ids) + len(extra or [])); continue
        t0 = time.time()
        def snap(ep, model, seed=seed):               # the weights as they were at the best epoch of stage 1
            C.save_probs(W.p(f"{name}_best_full_s{seed}.npz"), test_encs, predict(model, test_encs, cfg, device, tta))
        c = dict(cfg, seed=seed, epochs=epochs, select="last", return_last=True, swa_last=swa_last, patience=0,
                 ckpt_path=W.p(f"ckpt_{name}_s2_{seed}.pt"), save_every=W.save_every, snapshot_epochs=[best_ep] if 0 < best_ep < epochs else [], snapshot_fn=snap)
        model, groups, _ = setup(); model.to(device)
        hist, _, last, ex = C.fit(model, [encs[k] for k in all_ids] + list(extra or []), None, c, groups, device=device, log=log)
        for wn, st in (("final", ex["last"]), ("avg", ex["avg"])):
            if st is None: continue
            C.load_best(model, st); C.save_probs(W.p(f"{name}_{wn}_full_s{seed}.npz"), test_encs, predict(model, test_encs, c, device, tta))
        if not os.path.exists(W.p(f"{name}_best_full_s{seed}.npz")):        # best epoch == last epoch
            shutil.copy(W.p(f"{name}_final_full_s{seed}.npz"), W.p(f"{name}_best_full_s{seed}.npz"))
        W.put(key, dict(secs=time.time() - t0, epochs=epochs)); log(f"[{key}] done in {(time.time()-t0)/60:.1f} min")
        del model, groups, last, ex; free()
        if os.path.exists(c["ckpt_path"]): os.remove(c["ckpt_path"])
        autosave(W.out)


def _load(path):
    z = np.load(path); return {str(i): z[f"p_{i}"].astype(np.float32) for i in z["ids"]}


def assemble(W, name, docs, va_ids, test_docs, log=print):
    """per weights type: seed-averaged test probabilities -> one submission per decoding variant, named <name>__full_<weights>__<variant>."""
    segs = {k: C.segment(docs[k]["text"]) for k in va_ids}; gold = {k: docs[k]["spans"] for k in va_ids}
    tsegs = {k: C.segment(v["text"]) for k, v in test_docs.items()} if test_docs else {}
    index, files = [], []
    for wn in WEIGHTS:
        hp = W.p(f"{name}_{wn}_holdout_probs.npz")
        if not os.path.exists(hp): continue
        shutil.copy(hp, os.path.join(W.out, f"{name}_{wn}_holdout_probs.npz"))
        hv = D.score_variants(_load(hp), gold, segs)
        fulls = sorted(glob.glob(W.p(f"{name}_{wn}_full_s*.npz")))
        src, kind = fulls, "full"
        if not fulls: src, kind = [W.p(f"{name}_{wn}_dev_test_probs.npz")], "dev"
        if not os.path.exists(src[0]): continue
        tp = [_load(f) for f in src]; probs = {i: sum(t[i] for t in tp) / len(tp) for i in tp[0]}
        np.savez_compressed(os.path.join(W.out, f"{name}_{wn}_{kind}_test_probs.npz"), ids=np.array(list(probs)), **{f"p_{i}": p.astype(np.float16) for i, p in probs.items()})
        for vn, kw in D.VARIANTS.items():
            pred = D.decode_all(probs, tsegs, **kw)
            fn = os.path.join(W.out, "submissions", f"{name}__{kind}_{wn}__{vn}_submission.zip")
            C.write_submission(pred, test_docs, fn); files.append(fn)
            index.append(dict(file=os.path.basename(fn), weights=wn, variant=vn, trained_on=("all 70 docs, %d seeds" % len(src)) if kind == "full" else "train part only",
                              holdout_macro_F1_of_dev_model=round(hv[vn], 4), n_test_entities=sum(len(v) for v in pred.values())))
    json.dump(index, open(os.path.join(W.out, f"{name}_submissions_index.json"), "w"), indent=1)
    log(f"\n[{name}] submissions written (hold-out score = the dev model with the same weights and decoding, 14 documents -> +-0.03 noise):")
    for r in sorted(index, key=lambda r: -r["holdout_macro_F1_of_dev_model"])[:8]: log("   %.4f  %s" % (r["holdout_macro_F1_of_dev_model"], r["file"]))
    return index


def make_pseudo(test_docs, test_encs, probs, thr, tok=None, log=print):
    """Pseudo-labelled test documents: tags = Viterbi decode of `probs`; words whose most likely tag has probability < thr are IGNORED in the loss
    (tag -100), so only confident words are learned from."""
    import copy
    out = []; kept = tot = ent = 0
    for e in test_encs:
        ne = copy.copy(e); ne.spans = D.decode_doc(probs[e.id], e.ws, e.we)
        tg = C.tag_words(e.ws, e.we, ne.spans); conf = probs[e.id].max(1)
        ne.tags = np.where(conf >= thr, tg, -100).astype(np.int64); ne.soft = None; ne.id = "pl_" + e.id
        kept += int((ne.tags >= 0).sum()); tot += len(ne.tags); ent += int((ne.tags > 0).sum()); out.append(ne)
    log(f"pseudo-labels: {kept}/{tot} words kept (confidence >= {thr}), {ent} of them inside entities")
    return out


def pseudo_stage(W, name, setup, cfg, encs, tr_ids, va_ids, docs, test_docs, test_encs, base, device, tta, swa_last, thr, seeds, epochs, log=print):
    """self-training: (1) hold-out check = train part + pseudo test docs made by the DEV models; (2) all labelled docs + pseudo test docs made by the
    all-data models, one run per seed.  Files are named <name>_pl__full_<weights>__<variant>."""
    dev_p = _load(W.p(f"{name}_avg_dev_test_probs.npz"))
    r = stage1(W, name + "_pl", setup, cfg, encs, tr_ids, va_ids, test_encs, device, tta, swa_last, extra=make_pseudo(test_docs, test_encs, dev_p, thr))
    b0 = base["holdout"].get("avg", base["holdout"]["final"])["macro_F1"]; b1 = r["holdout"]["avg"]["macro_F1"]
    log(f"== PSEUDO-LABEL CHECK {name} (hold-out, avg weights): without {b0:.4f} -> with {b1:.4f} ({b1-b0:+.4f}; 14 docs = +-0.03 noise)")
    fulls = sorted(glob.glob(W.p(f"{name}_avg_full_s*.npz")))
    fp = {i: sum(p[i] for p in ps) / len(ps) for ps in [[_load(f) for f in fulls]] for i in ps[0]}
    stage2(W, name + "_pl", setup, cfg, encs, sorted(docs), test_encs, seeds, epochs, r["best_epoch"], device, tta, swa_last, extra=make_pseudo(test_docs, test_encs, fp, thr))
    log(f"pseudo-label submissions: {name}_pl__full_*  - submit them only if the check above is positive.")
    return assemble(W, name + "_pl", docs, va_ids, test_docs)