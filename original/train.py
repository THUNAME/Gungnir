import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import torch.nn.functional as F
from Tokendict import Tokendict
from Config import config
from model_v2 import TransformerModel, load_model
from load_data import tokenize_trainingdata
from Tools import create_autoregressive_mask
from Dataset import MyDataset
from torch.nn.utils.rnn import pad_sequence
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def collate_fn(batch):

    START = 2
    PAD = 5

    # DataLoader outputs a regular list, should not access batch[0].device
    # Input data is unified on CPU, will be moved to GPU in training loop
    sequences = [
        torch.cat([torch.tensor([START], dtype=torch.long), sample])
        for sample in batch
    ]

    # Left padding: reverse -> pad -> reverse back
    reversed_seqs = [seq.flip(0) for seq in sequences]
    padded_rev = pad_sequence(reversed_seqs, batch_first=True, padding_value=PAD)
    padded = padded_rev.flip(1)

    input_sequences_left = padded[:, :-1]
    target_sequences_left = padded[:, 1:]

    input_mask = (input_sequences_left != PAD).float()
    target_mask = (target_sequences_left != PAD).float()

    return input_sequences_left, input_mask, target_sequences_left, target_mask


def train():
    torch.manual_seed(0)
    np.random.seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------------------
    # Load data, vocab
    # ---------------------------
    tokendict = Tokendict(config=config)
    csv_list = tokendict.load_csv_data(config=config)
    tokendict.save_vocab(config=config)

    tokenized_dataset = []

    for row in csv_list:
        reordered = [row[6], row[2], row[3], row[1], row[0], row[4], row[5]]
        tokenized = tokenize_trainingdata(reordered, tokendict.vocab)
        tokenized_dataset.append(tokenized)

    dataset = MyDataset(tokenized_dataset, tokendict.vocab)

    dataloader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=2
    )

    # ---------------------------
    # Model setup
    # ---------------------------
    model = load_model(config=config, tokendict=tokendict).to(device)
    model.train()

    criterion = nn.CrossEntropyLoss(ignore_index=tokendict.vocab["PAD_TOKEN"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # scan dataset to get max seq len

    max_seq_len = 0
    for sample in tokenized_dataset:
        max_seq_len = max(max_seq_len, len(sample) + 1)  # +1 因为 collate_fn 会加 START_TOKEN

    # mask
    ar_mask = create_autoregressive_mask(max_seq_len).to(device)

    num_epochs = 20
    for epoch in range(num_epochs):
        running_loss = 0.0

        for batch in dataloader:
            input_seq, input_mask, target_seq, target_mask = batch

            input_seq = input_seq.to(device)
            input_mask = input_mask.to(device)
            target_seq = target_seq.to(device)

            seq_len = input_seq.size(1)

            mask = ar_mask[:seq_len, :seq_len]

            optimizer.zero_grad()
            outputs = model(input_seq, mask, src_key_padding_mask=input_mask)

            loss = criterion(
                outputs.reshape(-1, model.output_size),
                target_seq.reshape(-1)
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        logging.info(f"Epoch {epoch+1} Loss: {running_loss / len(dataloader)}")
        torch.save(model.state_dict(), config["model_path"] + ".pth")

    logging.info("Model saved!")
    return model



if __name__ == "__main__":
    start_time = time.time()
    model = train()
    end_time = time.time()
    logging.info("Training time: %f seconds", end_time - start_time)
