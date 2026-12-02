"""Autoregressive generation and exact top-k / nucleus filtering."""

import math

import torch
from torch.nn import functional as F


def filter_logits(logits, top_k=None, top_p=None):
    if top_k is not None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        count = min(top_k, logits.size(-1))
        values, indices = torch.topk(logits, count, dim=-1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)
    if top_p is not None:
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        values, indices = torch.sort(logits, descending=True, dim=-1)
        cumulative = F.softmax(values, dim=-1).cumsum(dim=-1)
        remove = cumulative >= top_p
        # Keep the token that crosses p, so the kept mass is at least p.
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        values = values.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)
    return logits


def generate(model, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, seed: int | None = None) -> list[int]:
    if not prompt_ids:
        raise ValueError("A nonempty prompt is required (there is no implicit BOS token)")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError("Prompt and continuation exceed block_size")
    if any(type(i) is not int or not 0 <= i < model.config.vocab_size for i in prompt_ids):
        raise ValueError("Prompt contains invalid token ids")
    # Validate optional filters even when greedy decoding bypasses sampling.
    device = next(model.parameters()).device
    filter_logits(torch.zeros(model.config.vocab_size, device=device), top_k, top_p)
    result = list(prompt_ids)
    if max_new_tokens == 0:
        return result
    rng = None
    if seed is not None:
        rng = torch.Generator(device=device).manual_seed(seed)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            cache = None
            for _ in range(max_new_tokens):
                if use_cache:
                    logits, _, cache = model(idx, past_kv=cache, use_cache=True)
                else:
                    idx = torch.tensor([result], dtype=torch.long, device=device)
                    logits, _ = model(idx)
                scores = logits[0, -1]
                if temperature == 0:
                    next_id = int(scores.argmax())
                else:
                    scores = filter_logits(scores / temperature, top_k, top_p)
                    next_id = int(torch.multinomial(F.softmax(scores, dim=-1), 1, generator=rng))
                result.append(next_id)
                if use_cache:
                    idx = torch.tensor([[next_id]], dtype=torch.long, device=device)
    finally:
        model.train(was_training)
    return result

