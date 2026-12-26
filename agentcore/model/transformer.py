"""Decoder-only Transformer (GPT-style) built from scratch.

Pre-norm blocks: RMSNorm -> causal multi-head self-attention with rotary position
embeddings (RoPE) -> residual -> RMSNorm -> SwiGLU feed-forward -> residual.
With ``config.bitnet=True`` every projection is a BitNet b1.58 ``BitLinear``; the
token embedding and output head stay in full precision, as in the BitNet paper.
"""

import math
from typing import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear
from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(head_dim: int, max_len: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D/2). Rotates interleaved feature pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class KVCache:
    """Per-layer key/value cache for fast autoregressive decoding."""

    def __init__(self, n_layer: int):
        self.layers = [dict() for _ in range(n_layer)]

    @property
    def past_len(self) -> int:
        k = self.layers[0].get("k")
        return 0 if k is None else k.size(2)


def _make_linear(cfg: ModelConfig):
    if cfg.bitnet:
        return lambda i, o: BitLinear(i, o)
    return lambda i, o: nn.Linear(i, o, bias=False)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        linear = _make_linear(cfg)
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.qkv = linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache: dict | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        past = 0
        if cache is not None:
            if "k" in cache:
                past = cache["k"].size(2)
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        dropout = self.dropout if self.training else 0.0
        if past == 0 and T > 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        linear = _make_linear(cfg)
        self.hidden = cfg.ffn_hidden
        self.gate_up = linear(cfg.n_embd, 2 * self.hidden)
        self.down = linear(self.hidden, cfg.n_embd)

    def forward(self, x):
        gate, up = self.gate_up(x).split(self.hidden, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, cache))
        return x + self.drop(self.mlp(self.norm2(x)))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope(cfg.head_dim, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.down.weight"):
                nn.init.normal_(p, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def device(self) -> torch.device:
        return self.tok_emb.weight.device

    def forward(self, idx, targets=None, kv_cache: KVCache | None = None, return_hidden=False):
        B, T = idx.shape
        past = kv_cache.past_len if kv_cache is not None else 0
        if past + T > self.cfg.block_size:
            raise ValueError(f"sequence length {past + T} exceeds block_size {self.cfg.block_size}")
        cos, sin = self.rope_cos[past : past + T], self.rope_sin[past : past + T]
        x = self.drop(self.tok_emb(idx))
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, kv_cache.layers[i] if kv_cache is not None else None)
        x = self.norm_f(x)
        if return_hidden:
            return x
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss

    @staticmethod
    def sample_token(logits, temperature=0.8, top_k=50, top_p=0.95, generator=None) -> int:
        if temperature <= 0:
            return int(torch.argmax(logits))
        logits = logits / temperature
        if top_k and top_k < logits.numel():
            kth = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumulative > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            logits = logits.masked_fill(remove.scatter(0, sorted_idx, remove), float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1, generator=generator))

    @torch.no_grad()
    def stream_generate(
        self,
        ids: Sequence[int],
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        stop_ids: Sequence[int] = (),
        repetition_penalty: float = 1.0,
    ) -> Iterator[int]:
        """Yield generated token ids one at a time, using a KV cache."""
        was_training = self.training
        self.eval()
        try:
            block = self.cfg.block_size
            ids = list(ids)[-block:]
            stop = set(stop_ids)
            cache = KVCache(self.cfg.n_layer)
            logits, _ = self(torch.tensor([ids], device=self.device), kv_cache=cache)
            for _ in range(max_new_tokens):
                next_logits = logits[0, -1].float()
                if repetition_penalty != 1.0:
                    seen = torch.tensor(sorted(set(ids[-64:])), device=next_logits.device)
                    vals = next_logits[seen]
                    next_logits[seen] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )
                tok = self.sample_token(next_logits, temperature, top_k, top_p)
                if tok in stop:
                    return
                yield tok
                ids.append(tok)
                if cache.past_len + 1 > block:
                    # context full: restart the cache on the most recent half of the window
                    cache = KVCache(self.cfg.n_layer)
                    window = ids[-(block // 2) :]
                    logits, _ = self(torch.tensor([window], device=self.device), kv_cache=cache)
                else:
                    logits, _ = self(torch.tensor([[tok]], device=self.device), kv_cache=cache)
        finally:
            self.train(was_training)

    def generate(self, ids, max_new_tokens=256, **kwargs) -> list[int]:
        return list(self.stream_generate(ids, max_new_tokens, **kwargs))
