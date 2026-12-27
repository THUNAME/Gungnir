"""Build the target CSV consumed by generate.py from routing prefixes."""

import argparse
import csv
import logging

import pandas as pd

from config import config
from utils import prefix_to_binary

logger = logging.getLogger(__name__)

def load_lookup_table(filename):
    df = pd.read_csv(
        filename, usecols=["as", "org_name", "category", "sub_category"]
    )
    return df.set_index("as").T.to_dict("list")


def prepare_target_csv(config):
    lookup = load_lookup_table(config["lookup_table"])
    with open(config["routing_prefix_file"], "r", encoding="utf-8") as infile, \
         open(config["target_csv"], "w", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        for line in infile:
            line = line.strip()
            if not line:
                continue
            try:
                routing_prefix, as_num = line.split("\t")
                as_num_int = int(as_num)
                if as_num_int in lookup:
                    org_name, category, sub_category = lookup[as_num_int]
                    row = [as_num, org_name, category, sub_category]
                else:
                    row = [as_num, "PAD_TOKEN", "PAD_TOKEN", "PAD_TOKEN"]
                row.append(prefix_to_binary(routing_prefix))
                row.append(config["target_type"])
                writer.writerow(row)
            except Exception as exc:
                logger.error("Error processing line %r: %s", line, exc)


def main():
    parser = argparse.ArgumentParser(
        description="Build target CSV rows from routing prefixes."
    )
    parser.add_argument("--target-type", default=config["target_type"])
    parser.add_argument(
        "--routing-prefix-file", default=config["routing_prefix_file"]
    )
    parser.add_argument("--target-csv", default=config["target_csv"])
    args = parser.parse_args()

    local_config = dict(config)
    local_config.update(
        target_type=args.target_type,
        routing_prefix_file=args.routing_prefix_file,
        target_csv=args.target_csv,
    )
    prepare_target_csv(local_config)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    main()
