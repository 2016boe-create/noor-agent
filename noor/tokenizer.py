"""Byte-level BPE tokenizer, trained from scratch (no external libraries).

Token layout:
  0 .. 255          raw bytes
  256 .. 256+M-1    BPE merges (in the order they were learned)
  256+M ..          special tokens (<user>, <assistant>, <tool>, </tool>, <end>, <mem>, </mem>)

Digits are always pre-tokenized one by one, so every number is a sequence of
single-digit tokens. That makes copying numbers (for the calculator tool)
much easier for a tiny model.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

SPECIAL_TOKENS = ["<user>", "<assistant>", "<tool>", "</tool>", "<end>", "<mem>", "</mem>"]


def _make_pattern(special_tokens):
    specials = "|".join(re.escape(t) for t in special_tokens)
    # order matters: specials first, then single digit, then a word chunk
    # (with an optional leading space), then '<', then whitespace.
    return re.compile(f"({specials}|\\d| ?[^\\s\\d<]+|<|\\s+)")


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=None):
        """merges: list of [a, b] pairs, in learned order."""
        self.merges_list = [tuple(m) for m in (merges or [])]
        self.merges = {pair: i for i, pair in enumerate(self.merges_list)}
        self.special_tokens = list(SPECIAL_TOKENS if special_tokens is None else special_tokens)
        self.pattern = _make_pattern(self.special_tokens)
        self._build_tables()

    def _build_tables(self):
        n_bytes = 256
        n_merges = len(self.merges_list)
        self.special_ids = {t: n_bytes + n_merges + i for i, t in enumerate(self.special_tokens)}
        self.id_to_special = {v: k for k, v in self.special_ids.items()}
        self.vocab_size = n_bytes + n_merges + len(self.special_tokens)
        self.id_to_bytes = []
        for i in range(n_bytes):
            self.id_to_bytes.append(bytes([i]))
        for a, b in self.merges_list:
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
        for t in self.special_tokens:
            self.id_to_bytes.append(t.encode("utf-8"))
        self.token_bytes = self.id_to_bytes

    # ------------------------------------------------------------------ encode
    def _merge_chunk(self, ids):
        merges = self.merges
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = 256 + best_rank
            a, b = best_pair
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode_ordinary(self, text):
        ids = []
        for m in self.pattern.finditer(text):
            chunk = m.group(0)
            if chunk in self.special_ids:
                ids.append(self.special_ids[chunk])
            else:
                ids.extend(self._merge_chunk(list(chunk.encode("utf-8"))))
        return ids

    def encode(self, text):
        return self.encode_ordinary(text)

    # ------------------------------------------------------------------ decode
    def decode(self, ids):
        out = bytearray()
        for i in ids:
            i = int(i)
            if 0 <= i < len(self.token_bytes):
                out.extend(self.token_bytes[i])
        return out.decode("utf-8", errors="replace")

    # --------------------------------------------------------------- save/load
    def to_dict(self):
        return {
            "type": "byte-level-bpe",
            "merges": [list(p) for p in self.merges_list],
            "special_tokens": self.special_tokens,
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(merges=d["merges"], special_tokens=d["special_tokens"])

    @classmethod
    def from_text(cls, text, num_merges=1024, special_tokens=None, verbose=False):
        """Train a fresh BPE tokenizer on text and return it."""
        special_tokens = list(SPECIAL_TOKENS if special_tokens is None else special_tokens)
        pattern = _make_pattern(special_tokens)
        word_freq = Counter()
        for m in pattern.finditer(text):
            chunk = m.group(0)
            if chunk in special_tokens:
                continue
            word_freq[chunk] += 1

        chunks = list(word_freq.keys())
        freqs = [word_freq[c] for c in chunks]
        words = [list(c.encode("utf-8")) for c in chunks]

        pair_counts = Counter()
        pair_words = defaultdict(set)
        for wi, ids in enumerate(words):
            f = freqs[wi]
            for a, b in zip(ids, ids[1:]):
                pair_counts[(a, b)] += f
                pair_words[(a, b)].add(wi)

        merges_list = []
        for step in range(num_merges):
            if not pair_counts:
                break
            # most frequent pair; deterministic tie-break on smaller ids
            best = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            pair, cnt = best
            if cnt < 2:
                break
            new_id = 256 + step
            merges_list.append(pair)
            affected = list(pair_words[pair])
            for wi in affected:
                ids = words[wi]
                if len(ids) < 2:
                    continue
                f = freqs[wi]
                for p, c in Counter(zip(ids, ids[1:])).items():
                    pair_counts[p] -= c * f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    pair_words[p].discard(wi)
                new_ids = []
                j = 0
                a, b = pair
                while j < len(ids):
                    if j < len(ids) - 1 and ids[j] == a and ids[j + 1] == b:
                        new_ids.append(new_id)
                        j += 2
                    else:
                        new_ids.append(ids[j])
                        j += 1
                words[wi] = new_ids
                for p, c in Counter(zip(new_ids, new_ids[1:])).items():
                    pair_counts[p] += c * f
                    pair_words[p].add(wi)
            for p in [p for p, c in pair_counts.items() if c <= 0]:
                del pair_counts[p]
            if verbose and (step + 1) % 100 == 0:
                print(f"  bpe merge {step + 1}/{num_merges}: {pair} count={cnt}", flush=True)

        return cls(merges=merges_list, special_tokens=special_tokens)
