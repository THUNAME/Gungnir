"""Autoregressive prefix generation for the original Gungnir pipeline."""

import logging
import time

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from config import config
from dataset import TokenSequenceDataset
from environment import PrefixEnvironment
from model import build_model
from tokenization import decode_generated_prefix, tokenize_inference_row
from utils import format_ipv6_address
from vocabulary import TokenVocabulary


def apply_top_p_filter(probs, top_p):
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    mask = cumulative_probs >= top_p
    has_met = mask.any(dim=-1, keepdim=True)
    cutoff = torch.where(
        has_met,
        mask.int().argmax(dim=-1, keepdim=True),
        torch.tensor(sorted_probs.size(-1), dtype=torch.long, device=probs.device),
    )
    sorted_indices_to_remove = (
        torch.arange(sorted_probs.size(-1), device=probs.device) > cutoff
    )

    batch_size, vocab_size = probs.shape
    rows = torch.arange(batch_size, device=probs.device).view(-1, 1).expand(-1, vocab_size)
    cols = sorted_indices
    probs[rows[sorted_indices_to_remove], cols[sorted_indices_to_remove]] = 0
    return probs / probs.sum(dim=-1, keepdim=True)


def collate_inference_batch(batch, device):
    sequences = [
        torch.cat([
            torch.tensor([2], dtype=torch.long, device=device),
            sample.to(device),
        ])
        for sample in batch
    ]
    reversed_seqs = [torch.flip(seq, [0]) for seq in sequences]
    padded_reversed = pad_sequence(
        reversed_seqs, batch_first=True, padding_value=5
    )
    padded_sequences_left = torch.flip(padded_reversed, [1])
    mask = (padded_sequences_left != 5).float()
    return padded_sequences_left, mask


def generate_prefixes(
    config,
    token_to_id,
    model,
    tokenized_dataset,
    device,
    max_length=20,
    temperature=1.0,
    top_p=0.5,
):
    dataset = TokenSequenceDataset(tokenized_dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
        collate_fn=lambda batch: collate_inference_batch(batch, device),
    )

    generated_prefixes = set()
    for batch_seq, mask in dataloader:
        src_key_padding_mask = mask == 0
        with torch.no_grad():
            for _ in range(max_length - 1):
                outputs = model(batch_seq, src_key_padding_mask=src_key_padding_mask)
                outputs = outputs[:, -1, :]
                probs = torch.softmax(outputs / temperature, dim=-1)
                probs = apply_top_p_filter(probs, top_p)
                next_token = torch.multinomial(probs, 1)
                batch_seq = torch.cat((batch_seq, next_token), dim=1)
                src_key_padding_mask = torch.cat(
                    [
                        src_key_padding_mask,
                        torch.tensor(
                            [[False]] * len(src_key_padding_mask), device=device
                        ),
                    ],
                    dim=1,
                )

            mask = batch_seq != token_to_id["PAD_TOKEN"]
            non_padded = [seq[mask[i]] for i, seq in enumerate(batch_seq)]
            for generated_sequence in non_padded:
                int_list = generated_sequence[6:].cpu().tolist()
                generated_prefixes.add("".join(map(str, int_list)))
    return generated_prefixes


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__name__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocabulary = TokenVocabulary(config=config)
    vocabulary.load_from_csv(config["population_csv"])
    model = build_model(config, vocabulary)
    model.load_state_dict(
        torch.load(config["model_path"] + ".pth", map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    example_row = [
        "64496",
        "Example Organization",
        "Computer and Information Technology",
        "Internet Service Provider (ISP)",
        "001000000000000100001101101110000001",
        "ICMPv6",
    ]
    tokenized = tokenize_inference_row(example_row, vocabulary.token_to_id)
    tokenized_dataset = [tokenized] * 200

    start_time = time.time()
    environment = PrefixEnvironment(config)
    prefixes = generate_prefixes(
        config, vocabulary.token_to_id, model, tokenized_dataset, device=device
    )
    logging.info("time: %.2f", time.time() - start_time)

    for prefix in prefixes:
        ipv6_address, bit_length = decode_generated_prefix(
            prefix, vocabulary.token_to_id, logger, environment
        )
        if ipv6_address is not None:
            logging.info(f"{format_ipv6_address(ipv6_address)}/{bit_length}")
