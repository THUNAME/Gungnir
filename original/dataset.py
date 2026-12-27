"""Dataset wrapper for tokenized IPv6 prefix sequences."""

import torch
from torch.utils.data import Dataset


class TokenSequenceDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.tensor(
            [int(token) for token in self.sequences[idx]],
            dtype=torch.long,
        )
