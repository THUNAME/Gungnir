"""Training entry point for the original Gungnir model."""

import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from config import config
from dataset import TokenSequenceDataset
from model import build_model
from tokenization import tokenize_training_row
from utils import create_causal_mask
from vocabulary import TokenVocabulary

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def collate_training_batch(batch):
    start_token = 2
    pad_token = 5

    sequences = [
        torch.cat([torch.tensor([start_token], dtype=torch.long), sample])
        for sample in batch
    ]
    reversed_seqs = [seq.flip(0) for seq in sequences]
    padded_rev = pad_sequence(
        reversed_seqs, batch_first=True, padding_value=pad_token
    )
    padded = padded_rev.flip(1)

    input_sequences = padded[:, :-1]
    target_sequences = padded[:, 1:]
    input_mask = (input_sequences != pad_token).float()
    target_mask = (target_sequences != pad_token).float()
    return input_sequences, input_mask, target_sequences, target_mask


def train_model():
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocabulary = TokenVocabulary(config=config)
    rows = vocabulary.load_from_csv(config["population_csv"])
    vocabulary.save(config["vocabulary_path"])

    tokenized_dataset = []
    for row in rows:
        reordered = [row[6], row[2], row[3], row[1], row[0], row[4], row[5]]
        tokenized_dataset.append(
            tokenize_training_row(reordered, vocabulary.token_to_id)
        )

    dataset = TokenSequenceDataset(tokenized_dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=True,
        collate_fn=collate_training_batch,
        pin_memory=True,
        num_workers=2,
    )

    model = build_model(config, vocabulary).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocabulary.token_to_id["PAD_TOKEN"]
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    max_seq_len = max(len(sample) + 1 for sample in tokenized_dataset)
    causal_mask = create_causal_mask(max_seq_len).to(device)

    num_epochs = 20
    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch in dataloader:
            input_seq, input_mask, target_seq, _ = batch
            input_seq = input_seq.to(device)
            input_mask = input_mask.to(device)
            target_seq = target_seq.to(device)
            seq_len = input_seq.size(1)
            mask = causal_mask[:seq_len, :seq_len]

            optimizer.zero_grad()
            outputs = model(input_seq, mask, src_key_padding_mask=input_mask)
            loss = criterion(
                outputs.reshape(-1, model.output_size), target_seq.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        logging.info("Epoch %d Loss: %f", epoch + 1, running_loss / len(dataloader))
        torch.save(model.state_dict(), config["model_path"] + ".pth")

    logging.info("Model saved!")
    return model


if __name__ == "__main__":
    start_time = time.time()
    train_model()
    logging.info("Training time: %f seconds", time.time() - start_time)
