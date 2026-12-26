#!/usr/bin/env python3
"""Build a compact mix that repairs tool triggers while keeping new domains.

After the long mixed run the model knew most programming/design facts but
started missing tool calls for rare prompts such as "كم الساعة". Tool examples
are rare in the base set, while each domain fact is repeated dozens of times,
so the gradient is dominated by domain answers. This builder oversamples the
tool-tagged base examples and keeps a balanced slice of everything else.

Usage:
    python3 scripts/build_repair_data.py [out_dir]   # default: data/repair
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from noor.corpus import example_to_text  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_split(out_dir, name, examples):
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(example_to_text(ex))


def tag_of(ex):
    text = "\n".join(m[1] for m in ex["messages"] if m[0] == "assistant")
    if "<tool>now" in text:
        return "time"
    if "<tool>calc" in text:
        return "calc"
    if "<tool>forget" in text:
        return "forget"
    if "<tool>remember" in text:
        return "remember"
    return "other"


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "repair")
    base = read_jsonl(os.path.join(ROOT, "data", "train.jsonl"))
    focus = read_jsonl(os.path.join(ROOT, "data", "focus", "train.jsonl"))
    domain = read_jsonl(os.path.join(ROOT, "data", "domains", "train.jsonl"))
    base_val = read_jsonl(os.path.join(ROOT, "data", "val.jsonl"))
    focus_val = read_jsonl(os.path.join(ROOT, "data", "focus", "val.jsonl"))
    domain_val = read_jsonl(os.path.join(ROOT, "data", "domains", "val.jsonl"))

    mult = {"time": 4, "calc": 2, "remember": 2, "forget": 2, "other": 1}
    train = []
    counts = {}
    for ex in base:
        t = tag_of(ex)
        counts[t] = counts.get(t, 0) + 1
        train.extend([ex] * mult[t])
    base_total = len(train)

    rng = random.Random(123)
    train.extend(rng.sample(focus, 2500))
    train.extend(domain)
    rng.shuffle(train)

    val = list(base_val) + list(focus_val) + list(domain_val)
    random.Random(124).shuffle(val)

    os.makedirs(out_dir, exist_ok=True)
    write_split(out_dir, "train", train)
    write_split(out_dir, "val", val)
    print(f"base tags: {counts}; base examples {len(base)} -> {base_total}; "
          f"focus 2500 + domain {len(domain)} -> train {len(train)}, val {len(val)}")


if __name__ == "__main__":
    main()
