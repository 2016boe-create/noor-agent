"""Encode corpus dialogues into token ids + assistant-only training mask."""
from __future__ import annotations

import json
import os

import numpy as np


def encode_example(tok, ex):
    """Return (ids, mask). mask=1 only on assistant text and <end>."""
    ids, mask = [], []

    def add(tokens, m):
        ids.extend(tokens)
        mask.extend([m] * len(tokens))

    mem_text = "<mem>\n" + "".join(line + "\n" for line in ex.get("mem", [])) + "</mem>\n"
    add(tok.encode(mem_text), 0)
    for role, text in ex["messages"]:
        add(tok.encode(f"<{role}>"), 0)
        add(tok.encode(text + "\n"), 1 if role == "assistant" else 0)
    add(tok.encode("<end>\n"), 1)
    return ids, mask


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_encoded(path, tok, max_seq=None):
    examples = load_jsonl(path)
    out = []
    for ex in examples:
        ids, mask = encode_example(tok, ex)
        if max_seq is not None and len(ids) > max_seq:
            ids, mask = ids[:max_seq], mask[:max_seq]
        out.append((np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.float32)))
    return out


def make_batch(examples, idxs):
    """Build padded (x, y, mask) arrays for a batch of variable-length examples."""
    batch = [examples[i] for i in idxs]
    maxlen = max(len(ids) for ids, _ in batch)
    B = len(batch)
    x = np.zeros((B, maxlen), dtype=np.int64)
    y = np.zeros((B, maxlen), dtype=np.int64)
    m = np.zeros((B, maxlen), dtype=np.float32)
    for i, (ids, mask) in enumerate(batch):
        L = len(ids)
        x[i, : L - 1] = ids[:-1]
        x[i, L - 1] = ids[L - 1]
        y[i, : L - 1] = ids[1:]
        m[i, : L - 1] = mask[1:]
    return x, y, m
