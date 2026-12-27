#!/usr/bin/env python3
"""统一 base-N token 编码：routing_prefix 与后缀一样按固定位宽符号编码。

约定：
- 先按目标位宽（base16 为 4 bit）把二进制串右侧补 0 到符号边界；
- 再按位宽切分为 token id（0..2**bits_per_token-1）；
- 原始前缀长度/目标长度仍由调用方单独保存，解码或截断候选时以原始长度为准，
  补出的 0 bit 只用于模型输入对齐，不会增加候选前缀长度。
"""
from __future__ import annotations

PREFIX_ENCODING_BASE16 = "base16_nibble_right_pad_v1"


def prefix_encoding_name(bits_per_token: int) -> str:
    if bits_per_token <= 0:
        raise ValueError("bits_per_token must be positive")
    if bits_per_token == 4:
        return PREFIX_ENCODING_BASE16
    return f"base{1 << bits_per_token}_symbol_right_pad_v1"


def prefix_bits_to_tokens(bits: str, bits_per_token: int = 4) -> list[int]:
    """将 routing_prefix 二进制串转成固定位宽符号 token，不足一个符号时右侧补 0。"""
    if bits_per_token <= 0:
        raise ValueError("bits_per_token must be positive")
    if not bits:
        return []
    if any(bit not in "01" for bit in bits):
        raise ValueError("routing_prefix must be a binary string")
    rem = len(bits) % bits_per_token
    padded = bits if rem == 0 else bits + ("0" * (bits_per_token - rem))
    return [
        int(padded[offset:offset + bits_per_token], 2)
        for offset in range(0, len(padded), bits_per_token)
    ]


def aligned_bits(bits: str, bits_per_token: int = 4) -> str:
    """返回补足到符号边界的 bit 串；调用方解码时仍应截断回原始长度。"""
    if bits_per_token <= 0:
        raise ValueError("bits_per_token must be positive")
    rem = len(bits) % bits_per_token
    return bits if rem == 0 else bits + ("0" * (bits_per_token - rem))


def truncate_bits(bits: str, original_length: int) -> str:
    """按原始前缀/目标长度截断，去掉用于符号对齐的补位。"""
    if original_length < 0 or original_length > len(bits):
        raise ValueError(f"invalid original_length={original_length} for bits len={len(bits)}")
    return bits[:original_length]
