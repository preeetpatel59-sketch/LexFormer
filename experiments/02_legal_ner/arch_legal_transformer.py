"""Legal-Transformer backbone + tokenizer, extracted from the Phase-1 notebook
(343a02b4-legal-transformer-100k-doc-more-steps.ipynb) for reuse in NER fine-tuning.

Self-contained: stdlib + torch + numpy only.

Checkpoint format (save_checkpoint_package, notebook cell 1):
    torch.save({"state_dict": {name: cpu_tensor}, "config": {"vocab_size","dim",
    "n_layers","n_heads","dropout","tied"}}, path)
  NOTE: config has NO max_len. The notebook rebuilds with max_len = SEQ_TOKENS+8 = 648
  (trained windows are 640 tokens = 512 prompt + 128 continuation). RoPE tables are
  non-persistent buffers (not in state_dict), so they can be rebuilt at any length.
Tokenizer format: LegalByteBPETokenizer.save() JSON {vocab, merges, pad_token_id,
  eos_token_id, padding_side}. There is no BOS token; specials are <pad>=0, <|endoftext|>=1.

CAUSAL SEMANTICS: this is a causal (GPT-style, pre-LN, RoPE) decoder trained only with
next-token prediction under a causal mask. hidden() is causal by default: the state at
position i sees tokens <= i only, so for NER the last sub-token of a word is the most
informed one, and right padding never affects real tokens. bb.set_bidirectional(True)
removes the causal mask (parameter names unchanged) but the model was NEVER trained that
way; expect distribution shift (it may still work after fine-tuning). Default False.
Position handling: RoPE (no learned positions); trained only on <=640 tokens. bb.max_len
= 640 (recommended trained length). Longer inputs run if <= the RoPE table size
(bb.rope_len, default 648; raise via load_backbone(max_len=...)) but are extrapolation.
"""
import json
import math
import os
import re as _re
import shutil
import tempfile
import time as _time
import zipfile
from collections import Counter, defaultdict as _defaultdict

import numpy as np  # noqa: F401  (part of the allowed dependency set)
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH = "legal_transformer"
TRAINED_SEQ_TOKENS = 640   # PROMPT_TOKENS(512)+CONT_TOKENS(128) in the notebook
NOTEBOOK_ROPE_LEN = TRAINED_SEQ_TOKENS + 8

# ======================= tokenizer (verbatim from notebook cell 6) =======================
def _bytes_to_unicode():
    """GPT-2's byte<->printable-unicode mapping -- the ONLY thing borrowed
    from GPT-2 here, and it is a fixed, parameter-free lookup TABLE, not
    learned merges or a learned vocabulary: every one of the 256 possible
    byte values gets a stable, always-mergeable printable character, so
    arbitrary bytes (including control bytes, or bytes that are only valid
    as part of a multi-byte UTF-8 sequence) can always be represented as BPE
    symbols and later reconstructed exactly -- there is never an
    out-of-vocabulary/unknown-byte case, exactly like GPT-2's own byte-level
    BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Pre-tokenization regex (GPT-2-style word splitting -- ASCII-only since this
# uses plain `re`, not the `regex` package this project deliberately avoids
# as a new dependency; fine here, this corpus is English legal text): keeps a
# leading space attached to the word/number/punctuation run it precedes,
# splits common contractions off as their own chunk, and treats any other
# whitespace run as its own chunk.
_PRETOK_RE = _re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


class LegalByteBPETokenizer:
    """From-scratch byte-level BPE tokenizer, trained on this project's OWN
    corpus. Base vocabulary = all 256 byte values (so any UTF-8 text always
    round-trips) + 2 reserved specials (pad, eos); everything above that is
    a merge LEARNED from this corpus by counting adjacent-symbol-pair
    frequencies and repeatedly merging the most frequent pair, the standard
    BPE algorithm. Implements the exact __call__/.decode/.pad_token_id/
    .eos_token_id/.padding_side/len() surface the rest of this notebook
    already uses (HF-tokenizer-compatible), so every other cell works
    completely unchanged."""

    PAD_TOKEN = "<pad>"
    EOS_TOKEN = "<|endoftext|>"

    def __init__(self):
        self.vocab = {}
        self.id_to_token = {}
        self.merge_rank = {}
        self.pad_token_id = None
        self.eos_token_id = None
        self.padding_side = "right"
        self._cache = {}

    def __len__(self):
        return len(self.vocab)

    def train(self, texts, target_vocab_size, sample_chars_per_doc=None, verbose=True):
        """Standard BPE training: (1) pre-tokenize into word-like chunks and
        count how often each DISTINCT chunk occurs (so the expensive work
        below is proportional to the number of unique chunk TYPES, not the
        number of chunk occurrences -- natural-language text repeats the
        same words constantly); (2) count adjacent-symbol-pair frequencies
        over those chunk types; (3) repeatedly merge the MOST frequent pair
        -- ties broken by the lexicographically smallest pair, per the
        standard algorithm -- until `target_vocab_size` is reached or no
        pair repeats anywhere in the sample. Uses the standard incremental-
        update optimization for step (3): track which chunk-types contain
        each pair (`pair_to_words`) and, after a merge, only re-count pairs
        for the (small) set of chunks that actually CONTAINED the merged
        pair, instead of rescanning the whole sample on every iteration --
        this is what keeps training tractable in pure Python."""
        t0 = _time.time()
        word_freq = Counter()
        for text in texts:
            if sample_chars_per_doc is not None:
                text = text[:sample_chars_per_doc]
            for m in _PRETOK_RE.finditer(text):
                sym = tuple(_BYTE_ENCODER[byte] for byte in m.group().encode("utf-8"))
                word_freq[sym] += 1

        self.vocab = {self.PAD_TOKEN: 0, self.EOS_TOKEN: 1}
        for i in range(256):
            self.vocab[_BYTE_ENCODER[i]] = len(self.vocab)
        self.pad_token_id = self.vocab[self.PAD_TOKEN]
        self.eos_token_id = self.vocab[self.EOS_TOKEN]

        words = {i: list(w) for i, w in enumerate(word_freq)}
        freqs = {i: c for i, (w, c) in enumerate(word_freq.items())}
        pair_counts = Counter()
        pair_to_words = _defaultdict(set)
        for wid, syms in words.items():
            f = freqs[wid]
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wid)

        n_merges_needed = target_vocab_size - len(self.vocab)
        n_merges_done = 0
        while n_merges_done < n_merges_needed and pair_counts:
            max_freq = max(pair_counts.values())
            # tie-break: lexicographically smallest pair among the max-frequency ones
            best = min(p for p, c in pair_counts.items() if c == max_freq)
            new_symbol = best[0] + best[1]
            self.merge_rank[best] = n_merges_done
            self.vocab[new_symbol] = len(self.vocab)

            for wid in list(pair_to_words.get(best, ())):
                syms, f = words[wid], freqs[wid]
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_to_words[p].discard(wid)
                merged, i = [], 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == best[0] and syms[i + 1] == best[1]:
                        merged.append(new_symbol); i += 2
                    else:
                        merged.append(syms[i]); i += 1
                words[wid] = merged
                for i in range(len(merged) - 1):
                    p = (merged[i], merged[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wid)
            pair_counts.pop(best, None)
            pair_to_words.pop(best, None)
            n_merges_done += 1

        self.id_to_token = {v: k for k, v in self.vocab.items()}
        if verbose:
            print(f"    BPE training: {n_merges_done} merges learned (target {n_merges_needed}) in "
                  f"{_time.time() - t0:.1f}s over {len(word_freq)} unique pretoken types "
                  f"-> final vocab size = {len(self.vocab)}")
        return self

    def _bpe(self, symbol_tuple):
        """Rank-based greedy merge application -- the standard EFFICIENT BPE
        encoding algorithm: repeatedly find the adjacent pair with the
        LOWEST learned merge rank (= earliest-learned = highest priority)
        anywhere in the current symbol sequence and merge just that one pair,
        instead of a naive re-scan of the whole merge list per candidate
        pair. Memoized per unique pretoken since the same words repeat
        constantly across a corpus this size, so repeat lookups are O(1)."""
        cached = self._cache.get(symbol_tuple)
        if cached is not None:
            return cached
        word = list(symbol_tuple)
        while len(word) > 1:
            best_rank, best_i = None, -1
            for i in range(len(word) - 1):
                r = self.merge_rank.get((word[i], word[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            word = word[:best_i] + [word[best_i] + word[best_i + 1]] + word[best_i + 2:]
        self._cache[symbol_tuple] = word
        return word

    def encode(self, text):
        ids = []
        for m in _PRETOK_RE.finditer(text):
            sym = tuple(_BYTE_ENCODER[byte] for byte in m.group().encode("utf-8"))
            for piece in self._bpe(sym):
                ids.append(self.vocab[piece])
        return ids

    def decode(self, ids, skip_special_tokens=True):
        """Concatenates byte-level token strings back into UTF-8 text via the
        byte-to-unicode mapping's inverse -- handles arbitrary bytes (not
        just valid standalone UTF-8) round-tripping correctly, same as
        GPT-2's byte-level BPE decoding."""
        special = {self.pad_token_id, self.eos_token_id}
        pieces = [self.id_to_token.get(int(i), "") for i in ids
                  if not (skip_special_tokens and int(i) in special)]
        raw = bytes(_BYTE_DECODER[c] for c in "".join(pieces) if c in _BYTE_DECODER)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        """Dumps this tokenizer's full learned state as JSON -- vocab,
        merges (in learned order, so rank = list index), and the special-
        token/padding bookkeeping -- so a LATER session can reconstruct an
        EQUIVALENT tokenizer via .load() below with NO corpus and NO
        retraining. `merge_rank`'s (symbol, symbol) tuple keys aren't
        directly JSON-serializable, so merges are stored as an ordered list
        of [symbol_a, symbol_b] pairs instead."""
        data = {
            "vocab": self.vocab,
            "merges": [list(pair) for pair, _rank in
                       sorted(self.merge_rank.items(), key=lambda kv: kv[1])],
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.eos_token_id,
            "padding_side": self.padding_side,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        """Reconstructs an equivalent tokenizer from a .save() JSON file --
        no corpus, no retraining. id_to_token is re-derived from vocab, and
        merge_rank is re-derived from the ordered merges list (rank = the
        list's index, since .save() dumped merges in learned order)."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = data["vocab"]
        tok.id_to_token = {int(v): k for k, v in tok.vocab.items()}
        tok.merge_rank = {tuple(pair): i for i, pair in enumerate(data["merges"])}
        tok.pad_token_id = data["pad_token_id"]
        tok.eos_token_id = data["eos_token_id"]
        tok.padding_side = data.get("padding_side", "right")
        return tok

    def __call__(self, text, max_length=None, truncation=False, padding=None, return_tensors=None):
        is_batch = isinstance(text, (list, tuple))
        texts = list(text) if is_batch else [text]
        all_ids = [self.encode(t) for t in texts]
        if truncation and max_length is not None:
            all_ids = [ids[:max_length] for ids in all_ids]
        lens = [len(ids) for ids in all_ids]

        if padding == "max_length" and max_length is not None:
            pad_to = max_length
        elif padding is True or padding == "longest":
            pad_to = max(lens) if lens else 0
        else:
            pad_to = None

        if pad_to is not None:
            if self.padding_side == "right":
                attn = [[1] * L + [0] * (pad_to - L) for L in lens]
                all_ids = [ids + [self.pad_token_id] * (pad_to - len(ids)) for ids in all_ids]
            else:
                attn = [[0] * (pad_to - L) + [1] * L for L in lens]
                all_ids = [[self.pad_token_id] * (pad_to - len(ids)) + ids for ids in all_ids]
        else:
            attn = [[1] * L for L in lens]

        if return_tensors == "pt":
            return {"input_ids": torch.tensor(all_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long)}
        return {"input_ids": all_ids if is_batch else all_ids[0],
                "attention_mask": attn if is_batch else attn[0]}


# ======================= model (verbatim from notebook cell 7; [ADDED] marks edits) =======================
def build_rope_cache(head_dim, max_len, device, base=10000.0):
    """Precomputes cos/sin lookup tables for RoPE, indexed by absolute
    position 0..max_len-1. RoPE encodes position by ROTATING each query/key
    vector by an angle proportional to its position (per frequency band) --
    unlike a learned nn.Embedding position table (used by every OTHER
    architecture in this project), this has zero trainable parameters and
    generalizes smoothly to positions never seen in training, since it is a
    fixed mathematical function of position rather than a learned lookup row.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (max_len, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (max_len, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin, pos_offset):
    """q,k: (B, n_heads, T, head_dim). pos_offset is a plain scalar (the
    STRUCTURAL column index this chunk starts at, matching the same
    "position = column index" convention every architecture in this project
    already uses -- see e.g. GraphProp's TokenPosEmbed(pos_offset=...)) --
    NOT a per-batch-row value, so the same slice of the cos/sin table is
    reused for every row in the batch, exactly like plain position embedding
    lookups are elsewhere in this project."""
    T = q.size(2)
    cos_t = cos[pos_offset:pos_offset + T].unsqueeze(0).unsqueeze(0)  # (1,1,T,head_dim)
    sin_t = sin[pos_offset:pos_offset + T].unsqueeze(0).unsqueeze(0)
    q_rot = q * cos_t + rotate_half(q) * sin_t
    k_rot = k * cos_t + rotate_half(k) * sin_t
    return q_rot, k_rot


USE_SDPA = True     # set False to get the original explicit attention


class CausalSelfAttention(nn.Module):
    """Real multi-head causal self-attention -- the actual novelty vs. every
    other architecture in this project, none of which have genuine
    attention keys/values. `cache=(k, v)` holds every PAST layer's keys and
    values; when provided, this step's newly computed k/v are concatenated
    onto it and attention is still computed over the FULL history, but the
    only new work this step does is the new token's query against that
    (cheap, already-materialized) history -- no recomputation of earlier
    positions' keys/values. This is a genuine KV-cache, verified numerically
    (see PHASE 7's correctness check) to produce IDENTICAL logits to a full,
    cache-free forward pass over the same tokens -- not an approximation,
    unlike GraphProp's receptive-field-truncation substitute (which has no
    keys/values to cache in the first place, since it isn't attention)."""

    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.wo = nn.Linear(dim, dim)
        self.attn_drop_p = dropout
        self.resid_drop = nn.Dropout(dropout)
        # [ADDED for NER reuse; plain attributes, not params/buffers -> state_dict unchanged]
        self.bidirectional = False   # True => causal mask disabled (never trained that way)
        self.key_pad_mask = None     # optional bool (B, Tk), True = real token; set by backbone.hidden()

    def forward(self, x, cos, sin, pos_offset=0, cache=None):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin, pos_offset)

        if cache is not None:
            past_k, past_v = cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)

        # CAUSAL MASK, built from STRUCTURAL query/key column indices (not
        # from RoPE's absolute-position values): both a full from-scratch
        # pass (cache=None, query cols == key cols) and an incremental
        # cached decode step (query cols are always the newest, appended-last
        # columns) satisfy "key column <= query column" by construction --
        # both prefill and cache growth only ever APPEND columns, never
        # insert out of order. Verified by a last-token perturbation test
        # (changing only the final token must not change any earlier
        # position's logits) before this was shipped.
        Tq, Tk = q.size(2), k.size(2)
        q_idx = torch.arange(Tk - Tq, Tk, device=x.device)
        k_idx = torch.arange(Tk, device=x.device)
        causal_mask = k_idx.unsqueeze(0) > q_idx.unsqueeze(1)  # True = disallowed (future)
        if self.bidirectional:  # [ADDED]
            causal_mask = torch.zeros_like(causal_mask)

        if USE_SDPA:    # [ADDED, speed] fused attention kernel (same maths as the explicit version below, far less memory traffic)
            allowed = ~causal_mask                                            # (Tq, Tk) True = may attend
            if self.key_pad_mask is not None:
                allowed = allowed[None, None] & self.key_pad_mask[:, None, None, :]   # (B,1,Tq,Tk)
                allowed = allowed | (k_idx.unsqueeze(0) == q_idx.unsqueeze(1))[None, None]   # a padded query row always sees itself (no NaN; its output is never used)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=self.attn_drop_p if self.training else 0.0)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(causal_mask, float("-inf"))
            if self.key_pad_mask is not None:  # [ADDED] finite fill so fully-masked (pad) rows stay finite
                att = att.masked_fill(~self.key_pad_mask[:, None, None, :], -1e9)
            att = F.softmax(att, dim=-1)
            att = F.dropout(att, p=self.attn_drop_p, training=self.training)
            out = att @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.resid_drop(self.wo(out)), new_cache


class TransformerMLP(nn.Module):
    """GELU MLP, 4x expansion -- standard Transformer feed-forward sublayer."""
    def __init__(self, dim, mult=4, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * mult)
        self.fc2 = nn.Linear(dim * mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN: LayerNorm -> sublayer -> residual add, for BOTH attention and
    the MLP (same training-stability reasoning GraphProp v5 adopted for its
    own stack)."""
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = TransformerMLP(dim, dropout=dropout)

    def forward(self, x, cos, sin, pos_offset=0, cache=None):
        a, new_cache = self.attn(self.ln1(x), cos, sin, pos_offset, cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class LegalTransformerLM(nn.Module):
    def __init__(self, vocab_size, dim=896, n_layers=24, n_heads=14, max_len=1024,
                 dropout=0.1, tie=True):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, dropout) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie:
            # Weight tying -- lm_head reuses the token embedding matrix
            # instead of learning its own vocab_size x dim matrix from
            # scratch (standard practice, used in GPT-2 itself); frees real
            # parameter budget for depth/width, same trick GraphProp v5 uses.
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(self.head_dim, max_len, device=torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # GPT-2-style small init (std=0.02): PyTorch's nn.Embedding/nn.Linear
        # defaults are far too large once this matrix ALSO serves as the
        # (tied) output projection -- huge random embedding rows produce
        # huge, near-random initial logits and a correspondingly huge initial
        # loss instead of the ~ln(vocab_size) a freshly initialized LM should
        # start near (verified numerically -- see PHASE 7's init-loss check).
        self.apply(self._init_weights)
        # Extra scaling for residual-stream OUTPUT projections: every block
        # ADDS its output onto the running residual stream, so with many
        # stacked layers that stream's variance would otherwise grow with
        # depth. Scaling just the attention output projection (wo) and the
        # MLP's final linear (fc2) by 1/sqrt(2*n_layers) keeps the residual
        # stream well-behaved regardless of stack depth (the same GPT-2 trick
        # GraphProp v5 already uses for its own out_proj/fc2 equivalents).
        residual_scale = (2 * n_layers) ** -0.5
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=0.02 * residual_scale)
            nn.init.normal_(blk.mlp.fc2.weight, mean=0.0, std=0.02 * residual_scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, kv_cache=None, pos_offset=0):
        """Returns (logits, new_kv_cache). new_kv_cache is a list (one entry
        per layer) of (k, v) tensors -- pass it back in as kv_cache on the
        NEXT call (with pos_offset advanced by however many new tokens were
        just fed) to continue decoding incrementally without recomputing
        anything already cached."""
        B, T = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        new_cache = []
        for i, blk in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x, lc = blk(x, self.rope_cos, self.rope_sin, pos_offset, layer_cache)
            new_cache.append(lc)
        logits = self.lm_head(self.norm_f(x))
        return logits, new_cache


# ============================== tokenizer wrapper ==============================
class LegalTokenizer(LegalByteBPETokenizer):
    """Notebook tokenizer + vocab_size / special ids / char offsets."""

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def pad_id(self):
        return self.pad_token_id

    @property
    def eos_id(self):
        return self.eos_token_id

    bos_id = None  # the notebook has no BOS token

    def encode_with_offsets(self, text):
        """-> (ids, offsets); offsets[i]=(char_start,char_end) in the ORIGINAL str.
        A token covering only part of a multi-byte char maps to that whole char (so two
        tokens can share a span). Starts are non-decreasing; spans leave no gaps."""
        ids, offs = [], []
        for m in _PRETOK_RE.finditer(text):
            chunk = m.group()
            base = m.start()
            b2c = []
            for ci, ch in enumerate(chunk):
                b2c.extend([base + ci] * len(ch.encode("utf-8")))
            sym = tuple(_BYTE_ENCODER[b] for b in chunk.encode("utf-8"))
            pos = 0
            for piece in self._bpe(sym):
                nb = len(piece)  # one symbol char per byte
                ids.append(self.vocab[piece])
                offs.append((b2c[pos], b2c[pos + nb - 1] + 1))
                pos += nb
        return ids, offs


def load_tokenizer(tok_path):
    return LegalTokenizer.load(tok_path)


# ================================ backbone ================================
def _resolve_ckpt(path):
    """Return (file_path, tmpdir_or_None). Handles Kaggle's unzipped-.pt folder."""
    if os.path.isfile(path):
        return path, None
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    root = None
    for dp, _dn, fn in os.walk(path):
        if "data.pkl" in fn:
            root = dp
            break
    if root is None:
        raise FileNotFoundError(f"{path} is a folder without data.pkl")
    prefix = os.path.splitext(os.path.basename(os.path.normpath(root)))[0] or "archive"
    tmpdir = tempfile.mkdtemp(prefix="legal_ckpt_")
    out = os.path.join(tmpdir, "ckpt.pt")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for dp, _dn, fn in os.walk(root):
            for f in sorted(fn):
                full = os.path.join(dp, f)
                z.write(full, arcname=prefix + "/" + os.path.relpath(full, root).replace(os.sep, "/"))
    return out, tmpdir


class Backbone:
    """Wraps LegalTransformerLM. See module docstring for causal semantics."""

    def __init__(self, model, cfg, rope_len):
        self.model = model
        self.config = dict(cfg)
        self.d_model = int(cfg["dim"])
        self.max_len = TRAINED_SEQ_TOKENS
        self.rope_len = rope_len
        self.n_params = sum(p.numel() for p in model.parameters())  # tied weights counted once
        self.bidirectional = False
        self.causal = True

    def set_bidirectional(self, flag: bool):
        """Disable (True) / restore (False) the causal mask. Model was only trained causally."""
        self.bidirectional = bool(flag)
        self.causal = not self.bidirectional
        for blk in self.model.blocks:
            blk.attn.bidirectional = self.bidirectional

    def hidden(self, input_ids, attention_mask=None):
        """Final hidden states after norm_f, before lm_head: FloatTensor[B,T,d_model].
        attention_mask (B,T) 1=real/0=pad is applied as a key padding mask only if it
        contains a zero. Honors model.train()/eval() (dropout)."""
        m = self.model
        B, T = input_ids.shape
        if T > self.rope_len:
            raise ValueError(f"sequence length {T} > RoPE table {self.rope_len}; "
                             f"load_backbone(..., max_len>={T}) (trained only up to {self.max_len})")
        kpm = None
        if attention_mask is not None:
            am = attention_mask.to(input_ids.device).bool()
            if not bool(am.all()):
                kpm = am
        attns = [blk.attn for blk in m.blocks]
        for a in attns:
            a.key_pad_mask = kpm
        try:
            x = m.drop(m.tok_emb(input_ids))
            for blk in m.blocks:
                x, _ = blk(x, m.rope_cos, m.rope_sin, 0, None)
            return m.norm_f(x)
        finally:
            for a in attns:
                a.key_pad_mask = None

    def linear_names(self):
        """Fully-qualified (relative to bb.model) names of nn.Linear in transformer blocks:
        blocks.i.attn.{wq,wk,wv,wo}, blocks.i.mlp.{fc1,fc2}. Excludes lm_head/embeddings."""
        return [n for n, mod in self.model.named_modules()
                if n.startswith("blocks.") and isinstance(mod, nn.Linear)]

    def block_modules(self):
        return list(self.model.blocks)


def load_backbone(ckpt_path, device="cpu", max_len=None, config=None):
    path, tmp = _resolve_ckpt(ckpt_path)
    try:
        pkg = torch.load(path, weights_only=False, map_location="cpu")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    if isinstance(pkg, dict) and "state_dict" in pkg:
        sd, cfg = pkg["state_dict"], dict(pkg.get("config") or {})
    else:
        sd, cfg = pkg, {}
    if config:
        cfg.update(config)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    if "vocab_size" not in cfg or "dim" not in cfg:  # raw state_dict fallback
        w = sd["tok_emb.weight"]
        cfg.setdefault("vocab_size", w.shape[0]); cfg.setdefault("dim", w.shape[1])
        cfg.setdefault("n_layers", 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")))
    for k in ("n_heads", "n_layers"):
        if k not in cfg:
            raise ValueError(f"checkpoint config lacks {k!r}; pass config={{'{k}': ...}}")
    cfg.setdefault("dropout", 0.1)
    cfg.setdefault("tied", "lm_head.weight" not in sd or sd["lm_head.weight"].data_ptr() == sd["tok_emb.weight"].data_ptr())
    rope_len = max(int(cfg.get("max_len", NOTEBOOK_ROPE_LEN)), int(max_len or 0))
    model = LegalTransformerLM(cfg["vocab_size"], dim=cfg["dim"], n_layers=cfg["n_layers"],
                               n_heads=cfg["n_heads"], max_len=rope_len,
                               dropout=cfg["dropout"], tie=cfg["tied"])
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if cfg["tied"]:  # a tied model may legitimately lack lm_head.weight in the file
        missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        print("!" * 70, f"\n!!! STATE_DICT MISMATCH  missing={missing[:10]} (n={len(missing)})  "
              f"unexpected={unexpected[:10]} (n={len(unexpected)})\n" + "!" * 70)
        raise RuntimeError("checkpoint does not match Legal-Transformer architecture")
    if cfg["tied"]:
        assert model.lm_head.weight is model.tok_emb.weight
    model.to(device)
    bb = Backbone(model, cfg, rope_len)
    bb.max_len = min(TRAINED_SEQ_TOKENS, rope_len)
    return bb