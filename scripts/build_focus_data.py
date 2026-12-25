#!/usr/bin/env python3
"""Build the focused rehearsal set used to fine-tune the final Noor checkpoint.

The base corpus (noor.corpus) covers math, facts, time, chat and memory, but a
1M-parameter model needs extra repetition for two weak spots:
  * recalling a name/likes that is the ONLY memory line, and answering honestly
    when memory is empty;
  * 3-digit addition written in words ("كم 125 زائد 378").
This script mixes dense target patterns with a small slice of the base corpus.

Usage:
    python3 scripts/build_focus_data.py [out_dir]   # default: data/focus
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from noor.corpus import NAMES, LIKES, example_to_text, gen_core_add, _pick, _is_ar  # noqa: E402
from noor.tools import remember  # noqa: E402

AR_NAMES = [n for n in NAMES if _is_ar(n)][:40]
EN_NAMES = [n for n in NAMES if not _is_ar(n)]
AR_LIKES = [x for x in LIKES if _is_ar(x)][:30]
EN_LIKES = [x for x in LIKES if not _is_ar(x)]


def gen_name(rng):
    name = _pick(rng, NAMES)
    mem = [f"الاسم: {name}"]
    q = _pick(rng, ["شنو اسمي"] * 4 + ["ما اسمي", "تتذكر اسمي", "تتذكر اسمي؟", "شسمي", "منو انا", "تعرفني"])
    r = _pick(rng, [f"اسمك {name}.", f"طبعا، اسمك {name}.", f"انت {name}."])
    return mem, [("user", q), ("assistant", r)]


def gen_empty(rng):
    q = _pick(rng, ["شنو اسمي"] * 5 + ["ما اسمي", "تتذكر اسمي؟"] + ["شنو تعرف عني", "شنو تتذكر عني"] * 2)
    if "اسمي" in q:
        r = _pick(rng, ["ما اعرف اسمك بعد، كدر تكلي؟", "لسه ما اعرف اسمك، شنو اسمك؟",
                        "ما اعرف اسمك بعد، كدر تكلي؟"])
    else:
        r = _pick(rng, ["ما عندي معلومات محفوظة عنك بعد.", "ما عندي معلومات محفوظة عنك بعد، شنو اسمك؟"])
    return [], [("user", q), ("assistant", r)]


def gen_both(rng):
    name, thing = _pick(rng, NAMES), _pick(rng, LIKES)
    mem = [f"الاسم: {name}", f"يحب: {thing}"]
    q = _pick(rng, ["شنو تعرف عني", "شنو تتذكر عني", "شنو اسمي", "شنو احب", "شنو معلوماتك عني"])
    if "اسمي" in q:
        r = f"اسمك {name}."
    elif "احب" in q:
        r = f"تحب {thing}."
    else:
        r = _pick(rng, [f"اعرف ان اسمك {name} وانك تحب {thing}.",
                        f"اسمك {name}، وتحب {thing}.", f"انت {name} وتحب {thing}."])
    return mem, [("user", q), ("assistant", r)]


def gen_save(rng):
    ar = rng.random() < 0.7
    name = _pick(rng, AR_NAMES if ar else EN_NAMES)
    if ar:
        q = _pick(rng, [f"اسمي {name}", f"تذكر ان اسمي {name}", f"احفظ اسمي {name}",
                        f"اسمي هو {name}", f"نادني {name}", f"اني اسمي {name}"])
        r = _pick(rng, [f"تذكرت اسمك {name}.", f"تمام، اسمك {name}، راح اتذكره.", f"سجلت اسمك {name}."])
    else:
        q = _pick(rng, [f"my name is {name}", f"remember my name is {name}"])
        r = _pick(rng, [f"Nice to meet you, {name}! I will remember your name.",
                        f"Got it, {name}. I will remember your name."])
    res = remember("name", name, {})
    return [], [("user", q), ("assistant", f"<tool>remember name={name}</tool>"),
                ("tool", res), ("assistant", r)]


def gen_save_like(rng):
    ar = rng.random() < 0.7
    thing = _pick(rng, AR_LIKES if ar else EN_LIKES)
    if ar:
        q = _pick(rng, [f"تذكر اني احب {thing}", f"احفظ اني احب {thing}",
                        f"انا احب {thing}", f"تذكر: احب {thing}"])
        r = _pick(rng, [f"تمام، تذكرت انك تحب {thing}.", f"تذكرت! انت تحب {thing}.",
                        f"سجلت انك تحب {thing}."])
    else:
        q = _pick(rng, [f"remember that I like {thing}", f"I like {thing}"])
        r = _pick(rng, [f"Got it, I will remember that you like {thing}.", f"Noted! You like {thing}."])
    res = remember("likes", thing, {})
    return [], [("user", q), ("assistant", f"<tool>remember likes={thing}</tool>"),
                ("tool", res), ("assistant", r)]


def build(seed, n, base):
    rng = random.Random(seed)
    out = []

    def add(mem, msgs):
        out.append({"mem": mem, "messages": [[r, t] for r, t in msgs]})

    for _ in range(n):
        p = rng.random()
        if p < 0.30:
            add(*gen_name(rng))
        elif p < 0.55:
            add(*gen_empty(rng))
        elif p < 0.70:
            add(*gen_both(rng))
        elif p < 0.82:
            add(*gen_save(rng))
        elif p < 0.88:
            add(*gen_save_like(rng))
        elif p < 0.94:
            add(*gen_core_add(rng))
        else:
            out.append(rng.choice(base))
    rng.shuffle(out)
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "focus")
    base_path = os.path.join(ROOT, "data", "train.jsonl")
    with open(base_path, encoding="utf-8") as f:
        base = [json.loads(line) for line in f]
    train = build(777, 4000, base)
    val = build(778, 300, base)
    os.makedirs(out_dir, exist_ok=True)
    for name, split in (("train", train), ("val", val)):
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for ex in split:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            for ex in split:
                f.write(example_to_text(ex))
    print(f"wrote {len(train)} focus train + {len(val)} focus val examples to {out_dir}")


if __name__ == "__main__":
    main()
