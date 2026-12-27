#!/usr/bin/env python3
"""在 TransformerModel（TransformerEncoder）上实现因果增量解码与 KV cache。"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class IncrementalKVCache:
    def __init__(self, model, batch_size: int, initial_length: int, max_length: int) -> None:
        layers = model.transformer_encoder.layers
        first_attn = layers[0].self_attn
        self.num_heads = first_attn.num_heads
        self.head_dim = first_attn.head_dim
        self.device = model.embedding.weight.device
        self.dtype = model.embedding.weight.dtype
        self.length = 0
        self.max_length = max_length
        self.keys = [
            torch.zeros(
                (batch_size, self.num_heads, max_length, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in layers
        ]
        self.values = [
            torch.zeros(
                (batch_size, self.num_heads, max_length, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in layers
        ]
        self.key_padding = torch.zeros(
            (batch_size, max_length), device=self.device, dtype=torch.bool
        )


def _qkv(layer, x):
    sa = layer.self_attn
    qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    batch_size, length, embed_dim = x.shape
    heads = sa.num_heads
    head_dim = sa.head_dim
    q = q.view(batch_size, length, heads, head_dim).transpose(1, 2)
    k = k.view(batch_size, length, heads, head_dim).transpose(1, 2)
    v = v.view(batch_size, length, heads, head_dim).transpose(1, 2)
    return q, k, v


def _out_projection(layer, attn):
    batch_size, heads, length, head_dim = attn.shape
    embed_dim = heads * head_dim
    attn = attn.transpose(1, 2).contiguous().view(batch_size, length, embed_dim)
    return layer.self_attn.out_proj(attn)


def _apply_ffn(layer, x):
    return layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))


def _apply_prefill_rope(model, q, k, cos, sin):
    if cos is None:
        return q, k
    from model_v2 import apply_rotary_pos_emb
    return apply_rotary_pos_emb(q, k, cos, sin)


def prefill_causal(
    model, input_ids: torch.Tensor, padding_mask: torch.Tensor, max_new_steps: int,
    output_weight: torch.Tensor | None = None, output_bias: torch.Tensor | None = None,
):
    """因果前向预填充：返回 last logits 与可复用的各层 KV cache。"""
    batch_size, length = input_ids.shape
    cache = IncrementalKVCache(model, batch_size, length, length + max_new_steps)
    x = model.embedding(input_ids)
    use_rope = bool(getattr(model, "use_rope", False))
    if use_rope:
        positions = torch.arange(length, dtype=torch.long, device=input_ids.device)
        rope_cos, rope_sin = model.rotary.cos_sin(positions, dtype=x.dtype)
    else:
        pe = model.positional_encoding.pe[:length].transpose(0, 1)
        x = x + pe
        rope_cos = rope_sin = None

    future = torch.triu(
        torch.ones((length, length), dtype=torch.bool, device=input_ids.device), diagonal=1
    )
    if bool(padding_mask.any()):
        causal = future.unsqueeze(0).expand(batch_size, length, length).clone()
        # 左 padding 的 PAD query 行允许看清全部非 PAD key，避免整行被 mask 成 NaN。
        causal[padding_mask] = False
        causal = causal.unsqueeze(1)
    else:
        causal = future.unsqueeze(0).unsqueeze(0)

    for layer_index, layer in enumerate(model.transformer_encoder.layers):
        q, k, v = _qkv(layer, x)
        if use_rope:
            q, k = _apply_prefill_rope(model, q, k, rope_cos, rope_sin)
        cache.keys[layer_index][:, :, :length, :] = k
        cache.values[layer_index][:, :, :length, :] = v
        scale = 1.0 / math.sqrt(layer.self_attn.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        key_pad = padding_mask.to(dtype=torch.bool)
        if bool(key_pad.any()):
            scores = scores.masked_fill(
                key_pad[:, None, None, :], float("-inf")
            )
        scores = scores.masked_fill(causal, float("-inf"))
        fully_masked = (scores == float("-inf")).all(dim=-1, keepdim=True)
        scores = torch.where(fully_masked, torch.zeros_like(scores), scores)
        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=layer.self_attn.dropout, training=layer.training)
        attn = _out_projection(layer, torch.matmul(weights, v))
        x = layer.norm1(x + layer.dropout1(attn))
        x = layer.norm2(x + _apply_ffn(layer, x))

    cache.key_padding[:, :length] = padding_mask
    cache.length = length
    if model.transformer_encoder.norm is not None:
        x = model.transformer_encoder.norm(x)
    if output_weight is not None:
        logits = F.linear(x[:, -1, :], output_weight, output_bias)
    else:
        logits = model.fc(x[:, -1, :])
    return logits, cache


def incremental_step(
    model, cache: IncrementalKVCache, token_ids: torch.Tensor, position: int,
    output_weight: torch.Tensor | None = None, output_bias: torch.Tensor | None = None,
):
    """输入一个新 token（batch,）并返回其位置 logits，同时追加 KV cache。"""
    if token_ids.dim() == 1:
        token_ids = token_ids.unsqueeze(1)
    if position != cache.length:
        raise ValueError(f"KV cache 位置不连续: expected {cache.length}, got {position}")
    x = model.embedding(token_ids)
    use_rope = bool(getattr(model, "use_rope", False))
    if use_rope:
        positions = torch.tensor([position], dtype=torch.long, device=x.device)
        rope_cos, rope_sin = model.rotary.cos_sin(positions, dtype=x.dtype)
    else:
        pe = model.positional_encoding.pe[position].view(1, 1, -1)
        x = x + pe
        rope_cos = rope_sin = None
    current_length = cache.length + 1
    if current_length > cache.max_length:
        raise ValueError("KV cache 长度超出预分配上限")

    for layer_index, layer in enumerate(model.transformer_encoder.layers):
        q, k, v = _qkv(layer, x)
        if use_rope:
            q, k = _apply_prefill_rope(model, q, k, rope_cos, rope_sin)
        cache.keys[layer_index][:, :, position:current_length, :] = k
        cache.values[layer_index][:, :, position:current_length, :] = v
        keys = cache.keys[layer_index][:, :, :current_length, :]
        values = cache.values[layer_index][:, :, :current_length, :]
        scale = 1.0 / math.sqrt(layer.self_attn.head_dim)
        scores = torch.matmul(q, keys.transpose(-2, -1)) * scale
        key_pad = cache.key_padding[:, :current_length]
        if bool(key_pad.any()):
            scores = scores.masked_fill(key_pad[:, None, None, :], float("-inf"))
        fully_masked = (scores == float("-inf")).all(dim=-1, keepdim=True)
        scores = torch.where(fully_masked, torch.zeros_like(scores), scores)
        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=layer.self_attn.dropout, training=layer.training)
        attn = _out_projection(layer, torch.matmul(weights, values))
        x = layer.norm1(x + layer.dropout1(attn))
        x = layer.norm2(x + _apply_ffn(layer, x))

    cache.length = current_length
    if model.transformer_encoder.norm is not None:
        x = model.transformer_encoder.norm(x)
    if output_weight is not None:
        return F.linear(x[:, -1, :], output_weight, output_bias)
    return model.fc(x[:, -1, :])
