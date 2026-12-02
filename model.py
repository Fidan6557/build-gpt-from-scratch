"""Small decoder-only language model; attention is explicit tensor arithmetic."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    ablation: str = "none"


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
                   for t in (q, k, v)]
        offset = 0 if past_kv is None else past_kv[0].size(2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        query_positions = torch.arange(offset, offset + length, device=x.device)
        key_positions = torch.arange(k.size(2), device=x.device)
        allowed = key_positions[None, :] <= query_positions[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(out), (k, v) if use_cache else None


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.up = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.down = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.gelu(self.up(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.post_ln = config.ablation == "post_ln"

    def forward(self, x, past_kv=None, use_cache=False):
        if self.post_ln:
            attn_out, present = self.attn(x, past_kv, use_cache)
            x = self.ln1(x + attn_out)
            x = self.ln2(x + self.mlp(x))
        else:
            attn_out, present = self.attn(self.ln1(x), past_kv, use_cache)
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if min(config.vocab_size, config.block_size, config.n_layer,
               config.n_head, config.n_embd) < 1:
            raise ValueError("All model dimensions must be positive")
        if config.n_embd % config.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if config.ablation not in {"none", "no_position", "post_ln"}:
            raise ValueError("Unknown architecture ablation")
        if not 0 <= config.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = (None if config.ablation == "no_position"
                                   else nn.Embedding(config.block_size, config.n_embd))
        self.dropout = nn.Dropout(config.dropout)
        # Register blocks without introducing an extra computational building block.
        for i in range(config.n_layer):
            self.add_module(f"block_{i}", Block(config))
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._initialize)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            with torch.no_grad():
                module.weight.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            with torch.no_grad():
                module.weight.fill_(1.0)
                module.bias.zero_()

    def forward(self, idx, targets=None, *, past_kv=None, use_cache=False):
        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError("idx must have shape [B, T] with T > 0")
        if past_kv is not None and len(past_kv) != self.config.n_layer:
            raise ValueError("Expected one cache entry per layer")
        offset = 0 if past_kv is None else past_kv[0][0].size(2)
        if offset + idx.size(1) > self.config.block_size:
            raise ValueError("Sequence exceeds block_size")
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(offset, offset + idx.size(1), device=idx.device)
            x = x + self.position_embedding(positions)
        x = self.dropout(x)
        present = []
        for i in range(self.config.n_layer):
            old = None if past_kv is None else past_kv[i]
            x, cache = getattr(self, f"block_{i}")(x, old, use_cache)
            if use_cache:
                present.append(cache)
        logits = self.lm_head(self.ln_final(x))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        if use_cache:
            return logits, loss, tuple(present)
        return logits, loss

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

