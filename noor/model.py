"""NoorLM: a small decoder-only Transformer written from scratch in NumPy.

Architecture (modern LLaMA-style, tiny):
  - byte-level BPE token embeddings, tied with the output projection
  - RMSNorm
  - multi-head causal self-attention with RoPE (rotary position embeddings)
  - SwiGLU feed-forward network
  - cross-entropy loss with an optional token mask (SFT on assistant turns)

Everything (forward AND backward) is implemented by hand in this file.
No PyTorch, no JAX, no autograd.
"""
from __future__ import annotations

import json
import math
import numpy as np


# --------------------------------------------------------------------------- ops
def rmsnorm_fwd(x, g, eps=1e-5):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(ms + eps)
    xhat = x * rstd
    y = xhat * g
    return y, (x, rstd, xhat, g)


def rmsnorm_bwd(dy, cache):
    x, rstd, xhat, g = cache
    dg = np.sum(dy * xhat, axis=tuple(range(dy.ndim - 1)))
    dxhat = dy * g
    d = x.shape[-1]
    c = np.sum(dxhat * x, axis=-1, keepdims=True)
    dx = rstd * dxhat - (rstd ** 3 / d) * x * c
    return dx, dg


def build_rope(seq_len, head_dim, base=10000.0):
    half = head_dim // 2
    freqs = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)
    ang = np.outer(pos, freqs)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rope_fwd(x, cos, sin):
    # x: (B, H, T, dh)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[: x.shape[2]][None, None, :, :]
    s = sin[: x.shape[2]][None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def rope_bwd(dy, cos, sin):
    half = dy.shape[-1] // 2
    dy1 = dy[..., :half]
    dy2 = dy[..., half:]
    c = cos[: dy.shape[2]][None, None, :, :]
    s = sin[: dy.shape[2]][None, None, :, :]
    return np.concatenate([dy1 * c + dy2 * s, -dy1 * s + dy2 * c], axis=-1)


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


# ------------------------------------------------------------------------- model
DEFAULT_CONFIG = dict(
    vocab_size=1284,
    d_model=128,
    n_layers=4,
    n_heads=4,
    d_ff=384,
    max_seq=192,
    rope_base=10000.0,
    seed=42,
)


class NoorLM:
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT_CONFIG)
        self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CONFIG})
        c = self.cfg
        self.V = c["vocab_size"]
        self.D = c["d_model"]
        self.L = c["n_layers"]
        self.H = c["n_heads"]
        self.F = c["d_ff"]
        self.T = c["max_seq"]
        assert self.D % self.H == 0
        self.dh = self.D // self.H
        self.cos, self.sin = build_rope(self.T, self.dh, c["rope_base"])
        self.params = self._init_params()

    def _init_params(self):
        rng = np.random.default_rng(self.cfg["seed"])
        D, F, L, V = self.D, self.F, self.L, self.V
        resid_scale = 0.02 / math.sqrt(2 * L)
        p = {}
        p["tok_emb"] = rng.normal(0, 0.02, (V, D)).astype(np.float32)
        for l in range(L):
            pre = f"l{l}."
            p[pre + "ln1"] = np.ones(D, dtype=np.float32)
            p[pre + "wqkv"] = rng.normal(0, 0.02, (D, 3 * D)).astype(np.float32)
            p[pre + "wo"] = rng.normal(0, resid_scale, (D, D)).astype(np.float32)
            p[pre + "ln2"] = np.ones(D, dtype=np.float32)
            p[pre + "w1"] = rng.normal(0, 0.02, (D, F)).astype(np.float32)
            p[pre + "w3"] = rng.normal(0, 0.02, (D, F)).astype(np.float32)
            p[pre + "w2"] = rng.normal(0, resid_scale, (F, D)).astype(np.float32)
        p["ln_f"] = np.ones(D, dtype=np.float32)
        return p

    def num_params(self):
        return sum(int(v.size) for v in self.params.values())

    # ---------------------------------------------------------------- forward
    def forward(self, idx, targets=None, loss_mask=None):
        """idx: (B, T) int. Returns logits, loss (or None), cache."""
        idx = np.asarray(idx, dtype=np.int64)
        B, T = idx.shape
        assert T <= self.T, f"sequence length {T} > max_seq {self.T}"
        D, H, dh, L = self.D, self.H, self.dh, self.L
        P = self.params
        cos, sin = self.cos, self.sin

        x = P["tok_emb"][idx]
        cache = {"layers": [], "x0": x}
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)
        scale = 1.0 / math.sqrt(dh)

        for l in range(L):
            pre = f"l{l}."
            h, ln1c = rmsnorm_fwd(x, P[pre + "ln1"])
            qkv = h @ P[pre + "wqkv"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            qr = rope_fwd(q, cos, sin)
            kr = rope_fwd(k, cos, sin)
            scores = (qr @ kr.transpose(0, 1, 3, 2)) * scale
            scores = np.where(causal, np.float32(-1e9), scores)
            attn_p = softmax(scores, axis=-1)
            attn = attn_p @ v
            attn_flat = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + attn_flat @ P[pre + "wo"]

            h2, ln2c = rmsnorm_fwd(x, P[pre + "ln2"])
            a = h2 @ P[pre + "w1"]
            b = h2 @ P[pre + "w3"]
            sig = 1.0 / (1.0 + np.exp(-a))
            z = (a * sig) * b
            x = x + z @ P[pre + "w2"]

            cache["layers"].append(
                dict(h=h, ln1=ln1c, qr=qr, kr=kr, v=v, p=attn_p, attn_flat=attn_flat,
                     h2=h2, ln2=ln2c, a=a, b=b, sig=sig, z=z)
            )

        xf, lnfc = rmsnorm_fwd(x, P["ln_f"])
        logits = xf @ P["tok_emb"].T
        cache["xf"] = xf
        cache["lnf"] = lnfc

        loss = None
        if targets is not None:
            tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
            mask = np.ones_like(tgt, dtype=np.float32) if loss_mask is None else np.asarray(loss_mask, dtype=np.float32).reshape(-1)
            logits_flat = logits.reshape(-1, self.V).astype(np.float64)
            m = np.max(logits_flat, axis=-1, keepdims=True)
            e = np.exp(logits_flat - m)
            probs = e / np.sum(e, axis=-1, keepdims=True)
            n = max(float(mask.sum()), 1.0)
            logp = np.log(probs[np.arange(len(tgt)), tgt] + 1e-12)
            loss = float(-np.sum(logp * mask) / n)
            cache["probs"] = probs.astype(logits.dtype)
            cache["mask"] = mask
            cache["targets"] = tgt
            cache["denom"] = n
        return logits, loss, cache

    # --------------------------------------------------------------- backward
    def backward(self, cache):
        P = self.params
        B, T = cache["x0"].shape[:2]
        D, H, dh, F, L = self.D, self.H, self.dh, self.F, self.L
        cos, sin = self.cos, self.sin
        scale = 1.0 / math.sqrt(dh)

        probs = cache["probs"].astype(np.float64)
        targets = cache["targets"]
        mask = cache["mask"]
        n = cache["denom"]
        dlogits = probs
        dlogits[np.arange(len(targets)), targets] -= 1.0
        dlogits = (dlogits * (mask / n)[:, None]).astype(np.float32)
        dlogits = dlogits.reshape(B, T, self.V)

        grads = {k: np.zeros_like(v) for k, v in P.items()}
        xf = cache["xf"]
        dlogits_flat = dlogits.reshape(B * T, self.V)
        grads["tok_emb"] += dlogits_flat.T @ xf.reshape(B * T, D)
        dxf = (dlogits_flat @ P["tok_emb"]).reshape(B, T, D)
        dx, dlnf = rmsnorm_bwd(dxf, cache["lnf"])
        grads["ln_f"] += dlnf

        for l in reversed(range(L)):
            pre = f"l{l}."
            lc = cache["layers"][l]

            # ---- SwiGLU FFN backward
            dout = dx
            z, a, b, sig, h2 = lc["z"], lc["a"], lc["b"], lc["sig"], lc["h2"]
            z2 = z.reshape(B * T, F)
            grads[pre + "w2"] += z2.T @ dout.reshape(B * T, D)
            dz = dout @ P[pre + "w2"].T
            silu_a = a * sig
            db = dz * silu_a
            dsilu = sig * (1.0 + a * (1.0 - sig))
            da = dz * b * dsilu
            h2_2 = h2.reshape(B * T, D)
            grads[pre + "w1"] += h2_2.T @ da.reshape(B * T, F)
            grads[pre + "w3"] += h2_2.T @ db.reshape(B * T, F)
            dh2 = da @ P[pre + "w1"].T + db @ P[pre + "w3"].T
            dx_ffn, dln2 = rmsnorm_bwd(dh2, lc["ln2"])
            grads[pre + "ln2"] += dln2
            dx = dx + dx_ffn

            # ---- attention backward
            dout = dx
            attn_flat = lc["attn_flat"]
            grads[pre + "wo"] += attn_flat.reshape(B * T, D).T @ dout.reshape(B * T, D)
            dattn_flat = dout @ P[pre + "wo"].T
            dattn = dattn_flat.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            p, v, qr, kr = lc["p"], lc["v"], lc["qr"], lc["kr"]
            dv = p.transpose(0, 1, 3, 2) @ dattn
            dp = dattn @ v.transpose(0, 1, 3, 2)
            dscores = p * (dp - np.sum(dp * p, axis=-1, keepdims=True))
            dscores = dscores * scale
            dqr = dscores @ kr
            dkr = dscores.transpose(0, 1, 3, 2) @ qr
            dq = rope_bwd(dqr, cos, sin)
            dk = rope_bwd(dkr, cos, sin)
            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
            dqkv = np.concatenate([dq, dk, dv], axis=-1)
            h = lc["h"]
            grads[pre + "wqkv"] += h.reshape(B * T, D).T @ dqkv.reshape(B * T, 3 * D)
            dhidden = dqkv @ P[pre + "wqkv"].T
            dx_attn, dln1 = rmsnorm_bwd(dhidden, lc["ln1"])
            grads[pre + "ln1"] += dln1
            dx = dx + dx_attn

        return grads

    # -------------------------------------------------------- inference (KV cache)
    def new_kv_cache(self):
        return [{"k": None, "v": None} for _ in range(self.L)]

    def forward_step(self, token_id, pos, kv_cache):
        """One token through the model using a KV cache. Returns logits (V,)."""
        P = self.params
        D, H, dh, L = self.D, self.H, self.dh, self.L
        scale = 1.0 / math.sqrt(dh)
        cos = self.cos[pos: pos + 1]
        sin = self.sin[pos: pos + 1]
        x = P["tok_emb"][np.asarray([token_id], dtype=np.int64)]  # (1, D)

        for l in range(L):
            pre = f"l{l}."
            h, _ = rmsnorm_fwd(x, P[pre + "ln1"])
            qkv = h @ P[pre + "wqkv"]  # (1, 3D)
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(1, 1, H, dh).transpose(0, 2, 1, 3)
            k = k.reshape(1, 1, H, dh).transpose(0, 2, 1, 3)
            v = v.reshape(1, 1, H, dh).transpose(0, 2, 1, 3)
            q = rope_fwd(q, cos, sin)
            k = rope_fwd(k, cos, sin)
            if kv_cache[l]["k"] is None:
                kv_cache[l]["k"] = k
                kv_cache[l]["v"] = v
            else:
                kv_cache[l]["k"] = np.concatenate([kv_cache[l]["k"], k], axis=2)
                kv_cache[l]["v"] = np.concatenate([kv_cache[l]["v"], v], axis=2)
            K = kv_cache[l]["k"]
            Vc = kv_cache[l]["v"]
            scores = (q @ K.transpose(0, 1, 3, 2)) * scale  # (1,H,1,T)
            attn_p = softmax(scores, axis=-1)
            attn = attn_p @ Vc  # (1,H,1,dh)
            attn_flat = attn.transpose(0, 2, 1, 3).reshape(1, D)
            x = x + attn_flat @ P[pre + "wo"]

            h2, _ = rmsnorm_fwd(x, P[pre + "ln2"])
            a = h2 @ P[pre + "w1"]
            b = h2 @ P[pre + "w3"]
            sig = 1.0 / (1.0 + np.exp(-a))
            z = (a * sig) * b
            x = x + z @ P[pre + "w2"]

        xf, _ = rmsnorm_fwd(x, P["ln_f"])
        return (xf @ P["tok_emb"].T)[0]

    # ------------------------------------------------------------- save/load
    def save(self, path):
        arrays = {k: v for k, v in self.params.items()}
        arrays["__config__"] = np.frombuffer(json.dumps(self.cfg).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        cfg = json.loads(bytes(data["__config__"].tobytes()).decode("utf-8"))
        model = cls(**cfg)
        for k in model.params:
            model.params[k] = data[k].astype(np.float32)
        return model


# ----------------------------------------------------------------------- sampler
def sample_token(logits, temperature=0.7, top_k=40, top_p=0.9, rng=None, banned=None):
    """Nucleus sampling. banned: optional set of token ids to forbid."""
    rng = rng or np.random.default_rng()
    logits = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    if banned:
        for b in banned:
            if 0 <= b < len(logits):
                logits[b] = -1e30
    if top_k and top_k < len(logits):
        idx = np.argpartition(logits, -top_k)[-top_k:]
        keep = np.full(len(logits), -np.inf)
        keep[idx] = logits[idx]
        logits = keep
    m = np.max(logits)
    e = np.exp(logits - m)
    p = e / np.sum(e)
    if top_p and 0 < top_p < 1:
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        cut = int(np.searchsorted(csum, top_p) + 1)
        keep = np.zeros_like(p)
        keep[order[:cut]] = p[order[:cut]]
        p = keep / keep.sum()
    return int(rng.choice(len(p), p=p))
