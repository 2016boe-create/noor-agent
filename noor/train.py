"""Train Noor-Small from scratch: BPE tokenizer + NumPy transformer + AdamW.

Usage:
    python3 -m noor.train --steps 1500 --batch 12 --lr 2.5e-3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from .dataset import load_encoded, make_batch
from .model import NoorLM
from .tokenizer import BPETokenizer


class AdamW:
    def __init__(self, params, betas=(0.9, 0.95), eps=1e-8):
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, lr, step, decay_keys=()):
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** step
        bc2 = 1.0 - b2 ** step
        decay_keys = set(decay_keys)
        for k, g in grads.items():
            m = self.m[k]
            v = self.v[k]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            mhat = m / bc1
            vhat = v / bc2
            p = params[k]
            if k in decay_keys:
                p *= 1.0 - lr * 0.1
            p -= lr * mhat / (np.sqrt(vhat) + eps)


def clip_grads(grads, max_norm=1.0):
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g.astype(np.float64) ** 2))
    norm = math.sqrt(total)
    if norm > max_norm and norm > 0:
        scale = max_norm / norm
        for k in grads:
            grads[k] *= scale
    return norm


def lr_at(step, max_lr, warmup, total_steps, min_ratio=0.1):
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def evaluate(model, val_examples, max_batches=20, batch_size=12, seed=0):
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(max_batches):
        idxs = rng.integers(0, len(val_examples), size=min(batch_size, len(val_examples)))
        x, y, m = make_batch(val_examples, idxs)
        _, loss, _ = model.forward(x, targets=y, loss_mask=m)
        losses.append(loss)
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--merges", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=384)
    ap.add_argument("--max-seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--reuse-tokenizer", action="store_true")
    ap.add_argument("--resume", default=None, help="checkpoint .npz to continue from")
    ap.add_argument("--init-best", type=float, default=float("inf"),
                    help="only save a new checkpoint once val_loss beats this (use previous best on resume)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t_start = time.time()

    # 1) tokenizer ---------------------------------------------------------
    tok_path = os.path.join(args.out, "tokenizer.json")
    if args.reuse_tokenizer and os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
        print(f"loaded tokenizer: vocab={tok.vocab_size}", flush=True)
    else:
        with open(os.path.join(args.data, "train.txt"), "r", encoding="utf-8") as f:
            text = f.read()
        print(f"training BPE tokenizer on {len(text) / 1e6:.2f} MB of text, merges={args.merges} ...", flush=True)
        t0 = time.time()
        tok = BPETokenizer.from_text(text, num_merges=args.merges, verbose=True)
        tok.save(tok_path)
        print(f"tokenizer ready in {time.time() - t0:.1f}s: vocab={tok.vocab_size}", flush=True)

    # 2) data --------------------------------------------------------------
    train_examples = load_encoded(os.path.join(args.data, "train.jsonl"), tok, max_seq=args.max_seq)
    val_examples = load_encoded(os.path.join(args.data, "val.jsonl"), tok, max_seq=args.max_seq)
    lens = np.array([len(ids) for ids, _ in train_examples])
    print(f"train examples={len(train_examples)} val={len(val_examples)} "
          f"tokens mean={lens.mean():.1f} max={lens.max()} >max_seq={(lens >= args.max_seq).sum()}", flush=True)

    # Pack all dialogues into one token stream (standard LM training):
    # position i predicts token i+1, and mask[i] says whether that target
    # token belongs to an assistant turn.
    X_parts, Y_parts, M_parts = [], [], []
    for ids, mask in train_examples:
        X_parts.append(ids[:-1])
        Y_parts.append(ids[1:])
        M_parts.append(mask[1:])
    X_stream = np.concatenate(X_parts)
    Y_stream = np.concatenate(Y_parts)
    M_stream = np.concatenate(M_parts)
    stream_len = len(X_stream)
    T_train = args.seq_len
    print(f"packed stream: {stream_len:,} tokens, {int(M_stream.sum()):,} assistant targets, "
          f"T={T_train} batch={args.batch} -> {args.batch * T_train} tokens/step, "
          f"1 epoch = {stream_len / (args.batch * T_train):.0f} steps", flush=True)

    # 3) model -------------------------------------------------------------
    model = NoorLM(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
                   n_heads=args.heads, d_ff=args.d_ff, max_seq=args.max_seq, seed=args.seed)
    if args.resume:
        model = NoorLM.load(args.resume)
        print(f"resumed from {args.resume}", flush=True)
    print(f"model: Noor-Small params={model.num_params():,} ({model.num_params() / 1e6:.2f}M) "
          f"d_model={model.D} layers={model.L} heads={model.H} d_ff={model.F} max_seq={model.T}", flush=True)

    decay_keys = [k for k in model.params if model.params[k].ndim == 2 and k != "tok_emb"]
    opt = AdamW(model.params)

    history = []
    best_val = args.init_best
    ckpt_path = os.path.join(args.out, "noor-small.npz")
    tokens_per_step = args.batch * T_train
    tokens_seen = 0
    t_last = time.time()

    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1, args.lr, args.warmup, args.steps, args.min_lr_ratio)
        starts = rng.integers(0, stream_len - T_train, size=args.batch)
        x = np.stack([X_stream[s: s + T_train] for s in starts])
        y = np.stack([Y_stream[s: s + T_train] for s in starts])
        m = np.stack([M_stream[s: s + T_train] for s in starts])
        _, loss, cache = model.forward(x, targets=y, loss_mask=m)
        grads = model.backward(cache)
        gnorm = clip_grads(grads, 1.0)
        opt.step(model.params, grads, lr, step, decay_keys)
        tokens_seen += int(m.sum())

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_last
            t_last = time.time()
            tok_s = args.log_every * tokens_per_step / max(dt, 1e-6) if step > 1 else 0
            print(f"step {step:5d}/{args.steps} loss={loss:.4f} lr={lr:.5f} gnorm={gnorm:.2f} "
                  f"~{tok_s:.0f} tok/s elapsed={time.time() - t_start:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_examples, max_batches=20, batch_size=args.batch)
            ppl = math.exp(min(val_loss, 20))
            print(f"  [eval] step={step} val_loss={val_loss:.4f} ppl={ppl:.2f}", flush=True)
            history.append({"step": step, "train_loss": loss, "val_loss": val_loss, "ppl": ppl,
                            "lr": lr, "tokens_seen": tokens_seen, "elapsed_s": round(time.time() - t_start, 1)})
            if val_loss < best_val:
                best_val = val_loss
                model.save(ckpt_path)
                meta = dict(step=step, val_loss=val_loss, ppl=ppl, params=model.num_params(),
                            tokens_seen=tokens_seen, elapsed_s=round(time.time() - t_start, 1),
                            args=vars(args))
                with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
                    json.dump({"best": meta, "history": history}, f, ensure_ascii=False, indent=2)
                print(f"  [saved] {ckpt_path} (best val_loss={best_val:.4f})", flush=True)

    print(f"done in {time.time() - t_start:.0f}s, best val_loss={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
