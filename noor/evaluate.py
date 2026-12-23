"""End-to-end evaluation of the trained Noor agent (real tool calls, real memory)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime

from .agent import NoorAgent


def run_suite(agent):
    results = []

    def check(name, prompt, predicate):
        before_mem = dict(agent.memory)
        before_log = len(agent.last_tool_log)
        reply = agent.chat(prompt)
        tools = agent.last_tool_log
        ok = False
        try:
            ok = bool(predicate(reply, tools, agent.memory))
        except Exception:
            ok = False
        results.append({"name": name, "prompt": prompt, "reply": reply, "tools": tools, "passed": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {prompt!r} -> {reply!r} tools={[(t['name'], t['arg'], t['result']) for t in tools]}")
        return ok

    agent.memory.clear()
    agent.reset_history()

    check("greeting", "هلو", lambda r, t, m: any(k in r for k in ("هلا", "مرحبا", "نور", "صباح", "مساء")))
    check("identity", "منو انت", lambda r, t, m: "نور" in r)
    check("not_hermes", "هل انت هرمس", lambda r, t, m: "نور" in r and ("لا" in r or "مو" in r or "not" in r.lower()))
    check("capabilities", "شنو تكدر تسوي", lambda r, t, m: ("حساب" in r or "حاسبة" in r) and "ذاكرة" in r)
    check("thanks", "شكرا", lambda r, t, m: any(k in r for k in ("العفو", "الرحب", "شكر", "welcome")))
    check("fact_france", "شنو عاصمة فرنسا", lambda r, t, m: "باريس" in r)
    check("fact_iraq", "شنو عملة العراق", lambda r, t, m: "دينار" in r)

    # calculator: the reply must echo the exact tool result
    def calc_ok(expected):
        return lambda r, t, m: bool(t) and t[-1]["name"] == "calc" and t[-1]["result"] == expected and expected in r

    check("math_mul", "كم 17 ضرب 6", calc_ok("102"))
    check("math_paren", "احسب (12+8)*3", calc_ok("60"))
    check("math_div", "كم 15 قسمة على 4", calc_ok("3.75"))
    check("math_add_en", "what is 6*7", calc_ok("42"))
    check("math_big", "كم 125 زائد 378", calc_ok("503"))

    # clock
    today = datetime.now()
    check("time", "كم الساعة", lambda r, t, m: bool(t) and t[-1]["name"] == "now" and t[-1]["result"] == today.strftime("%H:%M") and today.strftime("%H:%M") in r)
    check("date", "شنو تاريخ اليوم", lambda r, t, m: bool(t) and t[-1]["name"] == "now" and t[-1]["result"] == today.strftime("%Y-%m-%d") and today.strftime("%Y-%m-%d") in r)

    # memory: save, recall, forget
    check("remember_name", "اسمي علي", lambda r, t, m: bool(t) and t[-1]["name"] == "remember" and m.get("name") == "علي" and "علي" in r)
    check("recall_name", "شنو اسمي", lambda r, t, m: "علي" in r)
    check("remember_likes", "تذكر اني احب الشاي", lambda r, t, m: bool(t) and t[-1]["name"] == "remember" and m.get("likes") == "الشاي" and "الشاي" in r)
    check("recall_likes", "شنو احب", lambda r, t, m: "الشاي" in r)
    check("recall_all", "شنو تعرف عني", lambda r, t, m: "علي" in r and "الشاي" in r)
    check("forget_all", "امسح الذاكرة", lambda r, t, m: bool(t) and t[-1]["name"] == "forget" and not m)
    check("recall_empty", "شنو اسمي", lambda r, t, m: "علي" not in r and ("ما اعرف" in r or "ما عندي" in r or "don't know" in r))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/noor-small.npz")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None, help="optional JSON report path")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        mem_path = os.path.join(td, "memory.json")
        agent = NoorAgent(args.model, args.tokenizer, memory_path=mem_path,
                          temperature=args.temperature, seed=args.seed)
        results = run_suite(agent)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{passed}/{len(results)} checks passed")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"passed": passed, "total": len(results), "results": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
