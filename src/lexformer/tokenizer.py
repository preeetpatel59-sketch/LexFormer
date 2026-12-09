import math, json, os, re as _re, time as _time
from collections import Counter, defaultdict as _defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    # byte is character , bytes to unicode means give each character a unicode(unique number)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1)) # bs contains byte values
    cs = bs[:] # cs contains corresponding unicode -> unicode is unique no. corresponding to each byte
    n = 0
    # appending byte values and unicodes in list bs,cs
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs])) # returns dictionary which maps bytes to unicode 


_BYTE_ENCODER = _bytes_to_unicode() # Byte -> Unicode


_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()} # Unicode -> Byte  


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

    def __init__(self): # initialisation
        self.vocab = {}
        self.id_to_token = {}
        self.merge_rank = {}
        self.pad_token_id = None
        self.eos_token_id = None
        self.padding_side = "right"
        self._cache = {}

    def __len__(self):
        return len(self.vocab) # return no. of tokens in vocab

    # ========== TOKENIZER TRAINING: LEARN FREQUENT BYTE-PAIR MERGES ==========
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
        word_freq = Counter() # set counter to keep track of frequency of each word
        for text in texts: # text contains training data
            if sample_chars_per_doc is not None:
                text = text[:sample_chars_per_doc]
            for m in _PRETOK_RE.finditer(text): # pretok splits text into words
                sym = tuple(_BYTE_ENCODER[byte] for byte in m.group().encode("utf-8")) # set sym with id nd value pair
                word_freq[sym] += 1 # icrese count for that pair with +1

        # creating intial vocabulary , in starting it has only 2 values are there -> pad and eos token
        self.vocab = {self.PAD_TOKEN: 0, self.EOS_TOKEN: 1}
        for i in range(256): # we add all byte symbol in vocab 
            self.vocab[_BYTE_ENCODER[i]] = len(self.vocab) # initial vocab length will be 258
        self.pad_token_id = self.vocab[self.PAD_TOKEN]
        self.eos_token_id = self.vocab[self.EOS_TOKEN]

        words = {i: list(w) for i, w in enumerate(word_freq)} # words stores each unique word and word_freq stores its frequency
        freqs = {i: c for i, (w, c) in enumerate(word_freq.items())}
        pair_counts = Counter() # counter for unique pair count
        pair_to_words = _defaultdict(set)
        for wid, syms in words.items():
            f = freqs[wid]
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pair_counts[p] += f # pair counts
                pair_to_words[p].add(wid) # pair_to_words contains which pieces contains each pair

        n_merges_needed = target_vocab_size - len(self.vocab) # n. of merges needed to achieve target vocab size
        n_merges_done = 0
        # loop runs till required merges are done or no pair is there
        while n_merges_done < n_merges_needed and pair_counts:
            max_freq = max(pair_counts.values()) # select max freq pairs
            
            best = min(p for p, c in pair_counts.items() if c == max_freq)
            new_symbol = best[0] + best[1] # merges the 2 max freq pairs
            self.merge_rank[best] = n_merges_done # merge ranks is maintain to keep track of merge order which says about how frequent those pair would be who got merged
            self.vocab[new_symbol] = len(self.vocab) # update vocab nd size

            # now new token is added so did required updates
            for wid in list(pair_to_words.get(best, ())): # add new word in pair_of_words and it contains pieces were the word is present 
                syms, f = words[wid], freqs[wid]
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    pair_counts[p] -= f #  those pairs which got merged  so count decresed 
                    if pair_counts[p] <= 0: #if count 0 than remove that pair from pair counts
                        pair_counts.pop(p, None)
                    pair_to_words[p].discard(wid)
                merged, i = [], 0
                # building updated list for pairs after merging pairs , when we merge pair we remove old pairs and add new combined word
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == best[0] and syms[i + 1] == best[1]:
                        merged.append(new_symbol); i += 2
                    else:
                        merged.append(syms[i]); i += 1
                words[wid] = merged # updated list stored back in words
                # do changes in pair_of_words as we merged some pairs
                for i in range(len(merged) - 1):
                    p = (merged[i], merged[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wid)
            pair_counts.pop(best, None)
            pair_to_words.pop(best, None)
            n_merges_done += 1

        # after training finishes id_to_token vocabulary is created
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        if verbose:
            print(f"    BPE training: {n_merges_done} merges learned (target {n_merges_needed}) in "
                  f"{_time.time() - t0:.1f}s over {len(word_freq)} unique pretoken types "
                  f"-> final vocab size = {len(self.vocab)}")
        return self

    # ========== APPLY LEARNED BPE MERGE RULES START ==========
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
        while len(word) > 1: # length must be greater than 1 
            best_rank, best_i = None, -1
            for i in range(len(word) - 1):
                r = self.merge_rank.get((word[i], word[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            # select the word with lowest merged rankn because lowest merge rank means merged very early and we merge first who has high frequency thats why
            word = word[:best_i] + [word[best_i] + word[best_i + 1]] + word[best_i + 2:]
        self._cache[symbol_tuple] = word
        return word

    # ========== TEXT-TO-TOKEN-ID ENCODING START ==========
    def encode(self, text):
        ids = []
        for m in _PRETOK_RE.finditer(text):
            sym = tuple(_BYTE_ENCODER[byte] for byte in m.group().encode("utf-8"))
            for piece in self._bpe(sym):
                ids.append(self.vocab[piece])
        return ids

    # ========== TOKEN-ID-TO-TEXT DECODING START ==========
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

    # ========== SAVE TOKENIZER VOCABULARY AND MERGES START ==========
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
    # ========== LOAD SAVED TOKENIZER START ==========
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

    # ========== BATCH TOKENIZATION / PADDING / TENSOR OUTPUT START ==========
    def __call__(self, text, max_length=None, truncation=False, padding=None, return_tensors=None):
        is_batch = isinstance(text, (list, tuple))
        texts = list(text) if is_batch else [text]
        all_ids = [self.encode(t) for t in texts] # encoding all tokens in texts
        if truncation and max_length is not None: # truncation limits the text length
            all_ids = [ids[:max_length] for ids in all_ids]
        lens = [len(ids) for ids in all_ids] # len records length after truncation

        # add padding to make all input same length
        if padding == "max_length" and max_length is not None:
            pad_to = max_length
        elif padding is True or padding == "longest":
            pad_to = max(lens) if lens else 0
        else:
            pad_to = None

        # right and left padding means which side to add padding and maintain attention mask like  [5,6,7] -> padding -> [5,6,7,0,0] than iska attentionmask -> [1,1,1,0,0] , like 1 for real entry nd 0 for padding entries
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

