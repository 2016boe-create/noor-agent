"""NoorAgent: the agent runtime around the Noor-Small language model.

Loop:
  1. render the <mem> block + recent history + <user> message + <assistant>
  2. let the model generate tokens
  3. if the model emits <tool>...</tool>, execute the REAL tool (calculator,
     clock, persistent memory), feed the result back as <tool>RESULT and let
     the model continue until it produces the final answer + <end>.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .model import NoorLM, sample_token
from .tokenizer import BPETokenizer
from .tools import parse_tool_call, render_mem_block, run_tool

TOOL_NAMES = ("calc", "now", "remember", "forget")


class NoorAgent:
    def __init__(self, model_path="checkpoints/noor-small.npz", tokenizer_path="checkpoints/tokenizer.json",
                 memory_path=None, temperature=0.3, top_k=40, top_p=0.9, max_new_tokens=64,
                 history_turns=0, seed=None, verbose=False):
        self.model = NoorLM.load(model_path)
        self.tok = BPETokenizer.load(tokenizer_path)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.history_turns = history_turns
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose
        self.memory = {}
        self.history = []  # list of [role, text]
        self.memory_path = memory_path
        if memory_path and os.path.exists(memory_path):
            try:
                with open(memory_path, "r", encoding="utf-8") as f:
                    self.memory = json.load(f)
            except Exception:
                self.memory = {}
        self.end_id = self.tok.special_ids["<end>"]
        self.user_id = self.tok.special_ids["<user>"]
        self.assistant_id = self.tok.special_ids["<assistant>"]
        self.banned = {self.assistant_id, self.tok.special_ids["<mem>"], self.tok.special_ids["</mem>"]}
        self.last_tool_log = []

    # ------------------------------------------------------------------ memory
    def _save_memory(self):
        if self.memory_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.memory_path)), exist_ok=True)
            with open(self.memory_path, "w", encoding="utf-8") as f:
                json.dump(self.memory, f, ensure_ascii=False, indent=2)

    def reset_history(self):
        self.history = []

    # ------------------------------------------------------------------ prompt
    def build_prompt(self, user_text, history=None, memory=None):
        memory = self.memory if memory is None else memory
        history = self.history if history is None else history
        parts = [render_mem_block(memory)]
        if self.history_turns > 0:
            for role, text in history[-self.history_turns * 2:]:
                parts.append(f"<{role}>{text}\n")
        parts.append(f"<user>{user_text}\n<assistant>")
        return "".join(parts)

    def _fit_prompt(self, prompt_text, reserve):
        """Make sure prompt + reserve fits into the model context."""
        ids = self.tok.encode(prompt_text)
        limit = self.model.T - reserve
        if len(ids) <= limit:
            return ids
        # first try dropping old history turns from the prompt text
        hist = list(self.history)
        while hist:
            hist = hist[2:]
            alt = self.build_prompt_from_history_text(hist, prompt_text)
            ids_alt = self.tok.encode(alt)
            if len(ids_alt) <= limit:
                return ids_alt
        # last resort: keep the most recent tokens
        return ids[-limit:] if limit > 0 else ids[-self.model.T:]

    def build_prompt_from_history_text(self, hist, prompt_text):
        # prompt_text is rebuilt by replacing the history part; simple approach:
        # keep everything from '<user>' of the current turn onward
        mem_end = prompt_text.find("</mem>\n") + len("</mem>\n")
        cur_start = prompt_text.rfind("<user>")
        mem_part = prompt_text[:mem_end]
        cur_part = prompt_text[cur_start:]
        mid = "".join(f"<{r}>{t}\n" for r, t in hist)
        return mem_part + mid + cur_part

    # -------------------------------------------------------------- generation
    def _generate(self, prompt_text, max_new_tokens=None):
        max_new = min(max_new_tokens or self.max_new_tokens, self.model.T - 16)
        # keep the prompt intact (mem block + user message) and leave room to answer
        ids = self._fit_prompt(prompt_text, reserve=min(max_new, 48))
        kv = self.model.new_kv_cache()
        logits = None
        pos = 0
        for tid in ids:
            logits = self.model.forward_step(int(tid), pos, kv)
            pos += 1
        generated = []
        stopped_by = "length"
        for _ in range(max_new):
            logits_pen = logits.copy()
            # gentle repetition penalty on tokens generated in this span
            for t in set(generated):
                if logits_pen[t] > 0:
                    logits_pen[t] /= 1.12
                else:
                    logits_pen[t] *= 1.12
            tid = sample_token(logits_pen, temperature=self.temperature, top_k=self.top_k,
                               top_p=self.top_p, rng=self.rng, banned=self.banned)
            if tid == self.end_id:
                stopped_by = "end"
                break
            if tid == self.user_id:
                stopped_by = "user"
                break
            generated.append(tid)
            # decode the whole buffer so multi-byte UTF-8 tokens are never split
            generated_text = self.tok.decode(generated)
            if generated_text.rstrip().endswith("</tool>"):
                stopped_by = "tool"
                break
            if pos >= self.model.T:
                stopped_by = "context"
                break
            logits = self.model.forward_step(tid, pos, kv)
            pos += 1
        # clean up: remove trailing newline before markers
        text = generated_text.strip()
        return text, stopped_by

    # -------------------------------------------------------------------- chat
    def chat(self, user_text, max_tool_calls=3):
        self.last_tool_log = []
        prompt = self.build_prompt(user_text)
        current = prompt
        reply = ""
        for _ in range(max_tool_calls + 1):
            text, stop = self._generate(current)
            if self.verbose:
                print(f"    [model stop={stop}] {text!r}")
            if stop == "tool" and "<tool>" in text:
                call = text[text.rfind("<tool>"):]
                parsed = parse_tool_call(call)
                if parsed is None:
                    reply = text
                    break
                name, arg = parsed
                before = dict(self.memory)
                result = run_tool(name, arg, self.memory)
                if self.memory != before:
                    self._save_memory()
                self.last_tool_log.append({"name": name, "arg": arg, "result": result})
                current = current + text + "\n" + f"<tool>{result}\n<assistant>"
                reply = ""
                continue
            reply = text
            break
        reply = reply.strip()
        if not reply and self.last_tool_log:
            reply = f"تم: {self.last_tool_log[-1]['result']}"
        self.history.append(("user", user_text))
        self.history.append(("assistant", reply))
        if self.history_turns <= 0:
            self.history = []
        elif len(self.history) > self.history_turns * 2:
            self.history = self.history[-self.history_turns * 2:]
        return reply
