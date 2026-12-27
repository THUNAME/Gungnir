"""Transformer model used by the original (ICNP 2025) Gungnir pipeline."""

from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].transpose(0, 1)


class TransformerModel(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_heads,
        num_layers,
        output_size,
        max_len=5000,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        super().__init__()
        self.embedding = nn.Embedding(input_size, hidden_size).to(device)
        self.positional_encoding = SinusoidalPositionalEncoding(
            hidden_size, max_len=max_len
        ).to(device)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, batch_first=True
        ).to(device)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        ).to(device)
        self.fc = nn.Linear(hidden_size, output_size).to(device)

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.output_size = output_size
        self.device = device

    def forward(self, x, mask: Optional[torch.Tensor] = None, src_key_padding_mask=None):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(
            x, mask=mask, src_key_padding_mask=src_key_padding_mask
        )
        return self.fc(x)


def build_model(config, vocabulary):
    return TransformerModel(
        input_size=vocabulary.size(),
        hidden_size=config["hidden_size"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        output_size=vocabulary.size(),
    )
