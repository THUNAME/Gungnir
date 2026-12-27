"""Command-line entry point for FRP generation in the original pipeline."""

import argparse
import csv
import logging
import time

import torch

from config import config
from environment import PrefixEnvironment
from inference import generate_prefixes
from model import build_model
from tokenization import decode_generated_prefix, tokenize_inference_row
from utils import format_ipv6_address
from vocabulary import TokenVocabulary

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_frps(config, vocabulary, models, device):
    try:
        environment = PrefixEnvironment(config)
        tokenized_dataset = []

        with open(config["target_csv"], "r", encoding="utf-8") as infile:
            reader = csv.reader(infile)
            for input_token in reader:
                if not input_token:
                    continue
                tokenized = tokenize_inference_row(input_token, vocabulary.token_to_id)
                tokenized_dataset.extend(
                    [tokenized] * config["generations_per_context"]
                )

        prefixes = generate_prefixes(
            config,
            vocabulary.token_to_id,
            models[0],
            tokenized_dataset,
            top_p=0.6,
            max_length=20,
            device=device,
        )

        with open(config["output_file"], "a", encoding="utf-8") as outfile:
            for prefix in prefixes:
                ipv6_address, bit_length = decode_generated_prefix(
                    prefix, vocabulary.token_to_id, logger, environment
                )
                if ipv6_address:
                    addr = format_ipv6_address(ipv6_address)
                    outfile.write(f"{addr}/{bit_length}\n")

        logger.info(
            "FRP generation completed. Results saved to %s", config["output_file"]
        )
    except Exception as exc:
        logger.error("Error in generate_frps: %s", exc, exc_info=True)


def load_inference_models(config, vocabulary):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = []
        for idx in range(config["num_models"]):
            model = build_model(config, vocabulary)
            model.load_state_dict(
                torch.load(
                    config["model_path"] + ".pth",
                    map_location=device,
                    weights_only=True,
                )
            )
            model.to(device)
            model.eval()
            logger.info("Model %d loaded to %s", idx, device)
            models.append(model)
        return models, device
    except Exception as exc:
        logger.error("Failed to load models: %s", exc, exc_info=True)
        return None, None


def main():
    parser = argparse.ArgumentParser(
        description="Generate FRP candidates from a target CSV."
    )
    parser.add_argument("--target-type", default=config["target_type"])
    parser.add_argument("--seed-file", default=config["seed_file"])
    parser.add_argument("--target-csv", default=config["target_csv"])
    parser.add_argument("--output-file", default=config["output_file"])
    args = parser.parse_args()

    local_config = dict(config)
    local_config.update(
        target_type=args.target_type,
        seed_file=args.seed_file,
        target_csv=args.target_csv,
        output_file=args.output_file,
    )

    start_time = time.time()
    vocabulary = TokenVocabulary(config=local_config)
    vocabulary.load_from_csv(local_config["population_csv"])
    models, device = load_inference_models(local_config, vocabulary)
    if not models:
        logger.error("Failed to load models. Exiting.")
        return

    generate_frps(local_config, vocabulary, models, device)
    logger.info("Total execution time: %.2f seconds", time.time() - start_time)


if __name__ == "__main__":
    main()
