#!/usr/bin/env python3
"""Add extra empty-memory recall rehearsal on top of data/repair.

The repair stage restored tool triggers and kept domain knowledge, but when
memory was empty the model still sometimes invented a name (or called forget)
for "شنو اسمي". This builder duplicates the empty-memory recall examples from
the repair set so the honest fallback becomes the dominant answer while
memory-present recall examples stay as negative controls.

Usage:
    python3 scripts/build_repair2_data.py [src_dir] [out_dir]
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from noor.corpus import example_to_text  # noqa: E402

RECALL_Q = {
    "شنو اسمي", "تتذكر اسمي", "تتذكر اسمي؟", "ما اسمي", "شسمي", "منو انا", "تعرفني",
    "what is my name", "do you remember my name", "who am I",
    "شنو احب", "شنو الشي اللي احبه", "تتذكر شنو احب", "شنو اني احب",
    "what do I like", "do you remember what I like",
    "شنو تعرف عني", "شنو تتذكر عني", "شنو معلوماتك عني",
    "what do you know about me", "what do you remember about me",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_empty_recall(ex):
    if ex.get("mem"):
        return False
    users = [m[1] for m in ex["messages"] if m[0] == "user"]
    text = "".join(m[1] for m in ex["messages"] if m[0] == "assistant")
    return bool(users) and users[0] in RECALL_Q and "<tool>" not in text


def write_split(out_dir, name, examples):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(example_to_text(ex))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "repair")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "repair2")
    train = read_jsonl(os.path.join(src, "train.jsonl"))
    val = read_jsonl(os.path.join(src, "val.jsonl"))
    empty = [ex for ex in train if is_empty_recall(ex)]
    rng = random.Random(2026)
    train2 = list(train) + empty * 3
    rng.shuffle(train2)
    write_split(out_dir, "train", train2)
    write_split(out_dir, "val", val)
    print(f"empty recall examples: {len(empty)}; train {len(train)} -> {len(train2)}; val {len(val)}")


if __name__ == "__main__":
    main()
