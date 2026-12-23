"""Interactive / one-shot CLI for the Noor agent."""
from __future__ import annotations

import argparse
import json

from .agent import NoorAgent


def main():
    ap = argparse.ArgumentParser(description="Noor - a from-scratch AI agent")
    ap.add_argument("--model", default="checkpoints/noor-small.npz")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--memory", default="noor_memory.json")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("prompt", nargs="*", help="optional one-shot question")
    args = ap.parse_args()

    agent = NoorAgent(args.model, args.tokenizer, memory_path=args.memory,
                      temperature=args.temperature, seed=args.seed, verbose=args.verbose)

    if args.prompt:
        print(agent.chat(" ".join(args.prompt)))
        return

    print("نور جاهز! اكتب سؤالك. /quit للخروج، /reset لمسح المحادثة، /memory لعرض الذاكرة")
    while True:
        try:
            line = input("انت> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "خروج"):
            break
        if line == "/reset":
            agent.reset_history()
            print("نور> تم مسح المحادثة.")
            continue
        if line == "/memory":
            print("نور> الذاكرة:", json.dumps(agent.memory, ensure_ascii=False))
            continue
        reply = agent.chat(line)
        print(f"نور> {reply}")


if __name__ == "__main__":
    main()
