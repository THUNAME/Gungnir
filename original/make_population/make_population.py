"""Build Population CSV rows from FRP seed prefixes and BGP data."""

import ipaddress
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyasn

from config import config


def load_lookup_table(filename):
    df = pd.read_csv(filename, index_col=False)
    return df[["as", "org_name", "category", "sub_category"]]


def append_population_rows(seed_filename, config, active_type):
    lookup_table = load_lookup_table(config["lookup_table"])
    asndb = pyasn.pyasn(config["bgp_database"])
    result_rows = []

    with open(seed_filename, encoding="utf-8") as seed_file:
        for seed in seed_file:
            seed = seed.strip()
            if not seed:
                continue
            address, length_text = seed.split("/")
            length = int(length_text)
            ipv6_object = ipaddress.IPv6Address(address)
            as_num, routing_prefix = asndb.lookup(address)
            if routing_prefix is None:
                continue

            found = lookup_table[lookup_table["as"] == as_num]
            if found.empty:
                continue

            prefix_binary = format(int(ipv6_object), "0128b")
            _, routing_prefixlen = routing_prefix.split("/")
            routing_prefixlen = int(routing_prefixlen)
            common = {
                "routing_prefix": prefix_binary[:routing_prefixlen],
                "prefix": prefix_binary[:length],
                "active_type": active_type,
            }
            for _, row in found.iterrows():
                result_rows.append({
                    "as": row["as"],
                    "org_name": row["org_name"],
                    "category": row["category"],
                    "sub_category": row["sub_category"],
                    **common,
                })

    pd.DataFrame(result_rows).to_csv(
        config["output_csv"], index=False, mode="a", header=False
    )


def build_population_dataset(config):
    output_csv = config["output_csv"]
    pd.DataFrame(columns=[
        "as", "org_name", "category", "sub_category",
        "routing_prefix", "prefix", "active_type",
    ]).to_csv(output_csv, index=False, mode="w")

    filenames = os.listdir(config["seed_dir"])
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for filename in filenames:
            active_type = filename.split(".")[0]
            futures.append(
                executor.submit(
                    append_population_rows,
                    os.path.join(config["seed_dir"], filename),
                    config,
                    active_type,
                )
            )
        for future in futures:
            future.result()


if __name__ == "__main__":
    build_population_dataset(config)
