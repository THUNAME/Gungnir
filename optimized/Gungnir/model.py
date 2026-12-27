from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # Initialize positional encoding matrix with zeros
        pe = torch.zeros(max_len, d_model)
        # Create a tensor with position indices
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Calculate the divisor term from the formula
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        # Apply sine to even indices in the positional encoding matrix
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices in the positional encoding matrix
        pe[:, 1::2] = torch.cos(position * div_term)
        # Add batch dimension and transpose for broadcasting
        pe = pe.unsqueeze(0).transpose(0, 1)
        # Register the positional encoding matrix as a buffer
        self.register_buffer('pe', pe)

    def forward(self, x):
        # batch_first=True 输入按序列长度取位置，再广播到 batch 维。
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return x


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE：按 token 位置旋转 Q/K，使 attention 只依赖相对位置差。"""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq)

    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        """positions: 任意形状的整型张量，返回同形状+(head_dim,) 的 cos/sin。"""
        positions = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = positions.unsqueeze(-1) * self.inv_freq.to(device=positions.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q/k: [B, H, L, D]；cos/sin: [L, D] 或 [1, L, D] / [L] 形状。"""
    if cos.dim() == 1:
        cos = cos.view(1, 1, 1, -1)
        sin = sin.view(1, 1, 1, -1)
    elif cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryTransformerEncoderLayer(nn.Module):
    """post-LN Transformer encoder layer，在 self-attention 中应用 RoPE。

    子模块命名与 torch.nn.TransformerEncoderLayer 对齐（self_attn / linear1 /
    linear2 / norm1 / norm2 等），因此在线微调冻结和调试工具可继续复用。
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
        norm_first: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if not batch_first:
            raise ValueError("RotaryTransformerEncoderLayer only supports batch_first=True")
        if norm_first:
            raise ValueError("RotaryTransformerEncoderLayer only supports post-LN (norm_first=False)")
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)
        self.norm_first = False
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        if isinstance(activation, str):
            if activation == "relu":
                self.activation = F.relu
            elif activation == "gelu":
                self.activation = F.gelu
            else:
                raise ValueError(f"Unsupported activation: {activation}")
        else:
            self.activation = activation

    @staticmethod
    def _reshape_mask(mask: torch.Tensor, batch: int, heads: int, length: int) -> torch.Tensor:
        if mask.dim() == 2:
            return mask.view(1, 1, length, length)
        if mask.dim() == 3:
            if mask.shape[0] == batch * heads:
                return mask.view(batch, heads, length, length)
            if mask.shape[0] == batch:
                return mask.view(batch, 1, length, length)
        if mask.dim() == 4:
            if mask.shape[0] not in (1, batch) or mask.shape[1] not in (1, heads):
                raise ValueError(f"Unsupported attention mask shape: {tuple(mask.shape)}")
            return mask.expand(batch, heads, length, length)
        raise ValueError(f"Unsupported attention mask shape: {tuple(mask.shape)}")

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = src
        batch_size, length, d_model = x.shape
        sa = self.self_attn
        heads = sa.num_heads
        head_dim = sa.head_dim
        qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, length, heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, length, heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, length, heads, head_dim).transpose(1, 2)
        if cos is not None:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        if src_mask is not None:
            mask = self._reshape_mask(src_mask, batch_size, heads, length)
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(mask, float("-inf"))
            else:
                scores = scores + mask.to(scores.dtype)
        if src_key_padding_mask is not None:
            key_pad = src_key_padding_mask.to(dtype=torch.bool)
            scores = scores.masked_fill(key_pad[:, None, None, :], float("-inf"))
        if src_mask is not None or src_key_padding_mask is not None:
            fully_masked = (scores == float("-inf")).all(dim=-1, keepdim=True)
            scores = torch.where(fully_masked, torch.zeros_like(scores), scores)
        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=sa.dropout, training=self.training)
        attn = torch.matmul(weights, v)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, length, d_model)
        attn = sa.out_proj(attn)
        x = self.norm1(x + self.dropout1(attn))
        x = self.norm2(x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x))))))
        return x


class RotaryTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: nn.Module, num_layers: int, norm: Optional[nn.Module] = None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(
                output, src_mask=mask, src_key_padding_mask=src_key_padding_mask,
                cos=cos, sin=sin,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


# TransformerModel: A Transformer model based on PyTorch
# This model includes an embedding layer, optional positional encoding / RoPE,
# transformer encoder layers, and a fully connected layer.
class TransformerModel(nn.Module):
    def __init__(self,
                 input_size,  # The size of the input vocabulary
                 hidden_size,  # The number of features in the hidden state
                 num_heads,  # The number of attention heads in the transformer encoder
                 num_layers,  # The number of transformer encoder layers
                 output_size,  # The size of the output vocabulary
                 max_len=5000,  # The maximum length of the input sequences
                 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                 use_rope: bool = False,
                 rope_base: float = 10000.0):

        super(TransformerModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.output_size = output_size
        self.device = device
        self.use_rope = bool(use_rope)
        self.rope_base = float(rope_base)

        # Embedding layer: Converts input tokens to dense vectors of fixed size
        self.embedding = nn.Embedding(input_size, hidden_size).to(device)

        if self.use_rope:
            if hidden_size % num_heads != 0:
                raise ValueError("hidden_size must be divisible by num_heads for RoPE")
            head_dim = hidden_size // num_heads
            self.rotary = RotaryEmbedding(head_dim, base=self.rope_base).to(device)
            encoder_layer = RotaryTransformerEncoderLayer(
                hidden_size, num_heads, batch_first=True
            ).to(device)
            self.transformer_encoder = RotaryTransformerEncoder(encoder_layer, num_layers).to(device)
        else:
            self.positional_encoding = PositionalEncoding(hidden_size, max_len=max_len).to(device)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size, nhead=num_heads, batch_first=True
            ).to(device)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers).to(device)

        # Fully Connected Layer: Maps the hidden state to the output size
        self.fc = nn.Linear(hidden_size, output_size).to(device)

    def forward(self, x, mask: Optional[torch.Tensor] = None, src_key_padding_mask=None):
        # Embedding: Convert input tokens to dense vectors
        x = self.embedding(x)

        if self.use_rope:
            positions = torch.arange(x.size(1), dtype=torch.long, device=x.device)
            cos, sin = self.rotary.cos_sin(positions, dtype=x.dtype)
            x = self.transformer_encoder(
                x, mask=mask, src_key_padding_mask=src_key_padding_mask, cos=cos, sin=sin
            )
        else:
            # Positional Encoding: Add positional information to the embeddings
            x = self.positional_encoding(x)
            x = self.transformer_encoder(
                x, mask=mask, src_key_padding_mask=src_key_padding_mask
            )

        # Fully Connected Layer: Map the hidden state to the output size
        x = self.fc(x)
        return x


def load_model(config, tokendict):
    # Model parameter settings
    input_size = tokendict.size()  # Because the input is 0 and 1, add start, end, and padding tokens
    output_size = tokendict.size()  # The output is 0 and 1, add start, end, and padding tokens
    hidden_size = config["hidden_size"]
    num_heads = config["num_heads"]
    num_layers = config["num_layers"]

    model = TransformerModel(input_size, hidden_size, num_heads, num_layers, output_size)

    return model
