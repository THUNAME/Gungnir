"""Tokenization and decoding helpers for the original Gungnir pipeline."""

from config import config
from vocabulary import TokenVocabulary


def tokenize_training_row(row, token_to_id):
    if len(row) != 7:
        raise ValueError(f"training row must have 7 fields, got {len(row)}")
    sequence = []
    for value in row:
        if value in token_to_id:
            sequence.append(token_to_id[value])
    prefix = row[-1]
    for bit in prefix:
        sequence.append(int(bit))
    return sequence


def tokenize_inference_row(row, token_to_id):
    # Field order: active_type, category, sub_category, org_name, asn, prefix bits
    sequence = []
    for idx in (5, 2, 3, 1, 0):
        value = row[idx]
        sequence.append(token_to_id.get(value, token_to_id["UNSEED_TOKEN"]))
    prefix = row[4]
    for bit in prefix:
        sequence.append(int(bit))
    return sequence


def decode_generated_prefix(generated_bits, token_to_id, logger, environment):
    """Convert generated token IDs into a hexadecimal prefix and bit length."""
    bits = list(generated_bits)
    bits.append(str(token_to_id["END_TOKEN"]))
    try:
        end_idx = bits.index(str(token_to_id["END_TOKEN"]))
        bit_string = "".join(str(token) for token in bits[:end_idx])
        bit_length = min(len(bit_string), 128)

        if environment.is_subset_of_known(bit_string) or environment.is_checked(bit_string):
            return None, 0
        environment.add_known_binary(bit_string)

        padded = bit_string[:128].ljust(128, "0")
        hex_value = "{:X}".format(int(padded, 2))
        return hex_value, bit_length
    except Exception as exc:
        logger.error(f"Failed to decode generated prefix: {exc}", exc_info=True)
        return None, 0


if __name__ == "__main__":
    vocabulary = TokenVocabulary(config=config)
    rows = vocabulary.load_from_csv(config["population_csv"])
    example_row = [
        "64496",
        "Example Organization",
        "Computer and Information Technology",
        "Internet Service Provider (ISP)",
        "001000000000000100001101101110000001",
        "ICMPv6",
    ]
    print(tokenize_inference_row(example_row, vocabulary.token_to_id))
