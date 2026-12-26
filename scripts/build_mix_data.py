#!/usr/bin/env python3
"""Build the mixed rehearsal dataset: base + focus + programming/design domains.

The domain examples are duplicated twice so the new material gets enough
weight, while the full base and focus sets stay in the mix to prevent the
catastrophic forgetting seen with a 6% replay ratio.

Usage:
    python3 scripts/build_mix_data.py [out_dir]   # default: data/mix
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


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "mix")
    base = read_jsonl(os.path.join(ROOT, "data", "train.jsonl"))
    focus = read_jsonl(os.path.join(ROOT, "data", "focus", "train.jsonl"))
    domain = read_jsonl(os.path.join(ROOT, "data", "domains", "train.jsonl"))
    base_val = read_jsonl(os.path.join(ROOT, "data", "val.jsonl"))
    focus_val = read_jsonl(os.path.join(ROOT, "data", "focus", "val.jsonl"))
    domain_val = read_jsonl(os.path.join(ROOT, "data", "domains", "val.jsonl"))

    rng = random.Random(31337)
    train = list(base) + list(focus) + list(domain) + list(domain)
    rng.shuffle(train)
    val = list(base_val) + list(focus_val) + list(domain_val)
    rng.shuffle(val)

    os.makedirs(out_dir, exist_ok=True)
    write_split(out_dir, "train", train)
    write_split(out_dir, "val", val)
    print(f"wrote {len(train)} mix train ({len(base)} base + {len(focus)} focus + "
          f"2x{len(domain)} domain) + {len(val)} mix val to {out_dir}")


if __name__ == "__main__":
    main()
