import argparse
import ipaddress
import pandas as pd
import csv
from Tokendict import Tokendict
from Config import config


def load_lookuptable(filename):
    df = pd.read_csv(filename, usecols=["as", "org_name", "category", "sub_category"])
    # 转成 dict，AS号为 key，值为 [org_name, category, sub_category]，查询更快
    lookup_dict = df.set_index("as").T.to_dict("list")
    return lookup_dict


def trans_into_bin(routingprefix):
    address, length = routingprefix.split("/")
    length = int(length)
    ipv6_object = ipaddress.IPv6Address(address)
    bin_repr = format(int(ipv6_object), "0128b")
    return bin_repr[:length]


def make_Prediction(config, tokendict, model):


    # Load lookup table
    lookup_dict = load_lookuptable(config["lookuptablefile"])

    # Open routing prefix file and prediction output file
    with open(config["routingprefix_file"], "r", encoding="utf-8") as infile, \
         open(config["Prediction_path"], "w", newline="", encoding="utf-8") as outfile:

        writer = csv.writer(outfile)

        for line in infile:
            try:
                line = line.strip()
                if not line:
                    continue
                routingprefix, as_num = line.split("\t")
                as_num_int = int(as_num)

                if as_num_int in lookup_dict:
                    org_name, category, sub_category = lookup_dict[as_num_int]
                    input_token = [as_num, org_name, category, sub_category]
                else:
                    input_token = [as_num, "PAD_TOKEN", "PAD_TOKEN", "PAD_TOKEN"]

                input_token.append(trans_into_bin(routingprefix))
                input_token.append(config["target_type"])

                writer.writerow(input_token)

            except Exception as e:
                print(f"Error processing line: {line}")
                print(e)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make Predictions based on routing prefixes.")

    # 添加参数
    parser.add_argument('--target_type', type=str, default="ICMPv6", help='目标类型（必填参数）')
    parser.add_argument('--seedfile', type=str, default="data/FRPseed/ICMPv6.txt")
    parser.add_argument('--Prediction_path', type=str, default="Prediction/Target_ICMPv6.csv")
    parser.add_argument('--routingprefix_file', type=str, default="data/routingprefix.txt")

    # 解析参数
    args = parser.parse_args()

    config["target_type"] = args.target_type
    config["seedfile"] = args.seedfile
    config["Prediction_path"] = args.Prediction_path
    config["routingprefix_file"] = args.routingprefix_file

    tokendict = Tokendict(config=config)
    csv_list = tokendict.load_csv_data(config=config)
    make_Prediction(config=config, tokendict=tokendict, model=None)
