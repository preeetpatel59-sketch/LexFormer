"""Decoding variants for the word-tag probabilities (the tagging counterpart of temperature / top-k / top-p in text generation).

Why these and not a temperature: Viterbi picks the best PATH of summed log-probabilities, and dividing every log-probability by a temperature
does not change which path is best - so a temperature sweep would give identical submissions.  What does change the output:
  ob    'O' (no-entity) penalty added to log P(O): negative values make the tagger more willing to emit entities (recall up, precision down).
  topk  keep only the k most likely tags per word before Viterbi (everything else is forbidden).
  topp  nucleus: keep the smallest set of tags whose probabilities add up to p.
Variants are scored on the hold-out documents; the submissions are written for all of them and named by variant."""
import numpy as np
import ner_core as C

VARIANTS = {"viterbi": {}, "ob-0.5": dict(ob=-0.5), "ob-1.0": dict(ob=-1.0), "ob-1.5": dict(ob=-1.5), "topk2": dict(topk=2), "topp0.9": dict(topp=0.9)}


def _logp(p, ob=0.0, topk=0, topp=0.0, lb=None):
    q = np.clip(p, 1e-9, 1).astype(np.float64)
    if topk:
        drop = np.argsort(-q, 1)[:, topk:]; q = q.copy(); np.put_along_axis(q, drop, 1e-9, 1)
    if topp:
        o = np.argsort(-q, 1); sp = np.take_along_axis(q, o, 1); keep = (np.cumsum(sp, 1) - sp) < topp
        m = np.zeros(q.shape, bool); np.put_along_axis(m, o, keep, 1); q = np.where(m, q, 1e-9)
    lq = np.log(np.clip(q / q.sum(1, keepdims=True), 1e-9, 1)); lq[:, 0] += ob
    if lb is not None:                      # per-label bias: added to log P(B-l) and log P(I-l) (positive = emit label l more readily)
        for j, l in enumerate(C.LABELS):
            if lb[j]: lq[:, C.T2I["B-" + l]] += lb[j]; lq[:, C.T2I["I-" + l]] += lb[j]
    return lq


def decode_doc(p, ws, we, **kw):
    return C.decode(_logp(p, **kw), ws, we)


def decode_all(probs, segs, **kw):
    return {i: decode_doc(p, *segs[i], **kw) for i, p in probs.items()}


def score_variants(probs, golds, segs, variants=None):
    """-> {variant: strict macro-F1}"""
    out = {}
    for n, kw in (variants or VARIANTS).items():
        out[n] = C.strict_scores(golds, decode_all(probs, segs, **kw))["macro_F1"]
    return out