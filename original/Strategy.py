import argparse
import ipaddress
import pandas as pd
import torch
import csv
from model_v2 import TransformerModel, load_model
from Tokendict import Tokendict
from Config import config
from inference_v3 import predict_FRP
import logging
import os
from Environment import Environment
from multiprocessing import set_start_method
from load_data import tokenize_test_data, untokenize_data
from Tools import add_ipv6_colon
import time

set_start_method('spawn', force=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# -------------------------------
# Lookup Table
# -------------------------------
def load_lookuptable(filename):
    try:
        df = pd.read_csv(filename)
        df = df[["category","sub_category", "org_name", "as"]]
        logger.info(f"Successfully loaded lookup table from {filename}")
        return df
    except Exception as e:
        logger.error(f"Failed to load lookup table from {filename}: {e}")
        return None

# -------------------------------
# IPv6 to binary
# -------------------------------
def trans_into_bin(routingprefix):
    try:
        address, length = routingprefix.split("/")
        length = int(length)
        ipv6_object = ipaddress.IPv6Address(address)
        bin_repr = format(int(ipv6_object), '0128b')
        logger.debug(f"{routingprefix} -> {bin_repr[:length]}")
        return bin_repr[:length]
    except Exception as e:
        logger.error(f"Failed to convert {routingprefix} to binary: {e}")
        return None

# -------------------------------
# Strategy Execution
# -------------------------------
def do_Strategy(config, tokendict, models,device):
    try:
        environment = Environment(config)
        tokenized_Dataset = []

        # 使用 csv.reader 直接迭代，减少内存开销
        with open(config["Prediction_path"], 'r', encoding='utf-8') as infile:
            reader = csv.reader(infile)
            for input_token in reader:
                # 批量扩展 tokenized 数据
                tokenized_Dataset.extend([tokenize_test_data(input_token, tokendict.vocab)] * config["num_genarate_FRP"])

        frps = predict_FRP(config, tokendict.vocab, models[0], tokenized_Dataset,
                        top_p=0.6, max_length=20, device=device)


        # 写入生成的 FRP
        with open(config["genarate_FRP_path"], "a", encoding="utf-8") as outfile:
            for frp in frps:
                ipv6_address, bin_length = untokenize_data(frp, tokendict.vocab, logger, environment)
                if ipv6_address:
                    ipv6_address = add_ipv6_colon(ipv6_address)
                    outfile.write(f"{ipv6_address}/{bin_length}\n")

        logger.info(f"FRP generation completed. Results saved to {config['genarate_FRP_path']}")

    except Exception as e:
        logger.error(f"Error in do_Strategy: {e}", exc_info=True)

# ---------------------------
# Load models
# ---------------------------
def load_models(config, tokendict):
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        models = []
        for i in range(config["num_models"]):
            model = load_model(config, tokendict)
            model.load_state_dict(torch.load(config["model_path"]+".pth", map_location=device, weights_only=True))
            model.to(device)
            model.eval()
            logger.info(f"Model {i} loaded to {device}")
            models.append(model)
        return models, device
    except Exception as e:
        logger.error(f"Failed to load models: {e}", exc_info=True)
        return None, None


# -------------------------------
# Main
# -------------------------------
def main():

    parser = argparse.ArgumentParser(description="Make Predictions based on routing prefixes.")

    # 添加参数
    parser.add_argument('--target_type', type=str, default="ICMPv6", help='目标类型（必填参数）')
    parser.add_argument('--seedfile', type=str, default="data/FRPseed/ICMPv6.txt")
    parser.add_argument('--Prediction_path', type=str, default="Prediction/Target_ICMPv6.csv")
    parser.add_argument('--genarate_FRP_path', type=str, default="Prediction/PredictionFRP_ICMPv6.txt")

    # 解析参数
    args = parser.parse_args()

    config["target_type"] = args.target_type
    config["seedfile"] = args.seedfile
    config["Prediction_path"] = args.Prediction_path
    config["genarate_FRP_path"] = args.genarate_FRP_path


    start_time = time.time()

    tokendict = Tokendict(config=config)
    csv_list = tokendict.load_csv_data(config=config)

    # 在 main 调用时传 device
    models, device = load_models(config, tokendict)

    if not models:
        logger.error("Failed to load models. Exiting.")
        return

    do_Strategy(config, tokendict, models, device)

    end_time = time.time()
    logger.info(f"Total execution time: {end_time - start_time:.2f} seconds")

if __name__ == '__main__':
    CUDA_LAUNCH_BLOCKING = 1
    main()
