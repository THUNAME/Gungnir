import csv
from Config import config


class Tokendict:  # 恢复原来的类名，确保导入时能找到
    def __init__(self, config):
        self.config = config
        self.vocab = {
            0: 0,
            1: 1,
            "START_TOKEN": 2,
            "END_TOKEN": 3,
            "UNSEED_TOKEN": 4,
            "PAD_TOKEN": 5
        }

    def size(self):
        return len(self.vocab)

    def load_csv_data(self, config):
        with open(config["dataset"], 'r') as data_file:
            reader = csv.reader(data_file)
            next(reader)  # 跳过表头
            csv_lists = [row for row in reader]

        target_columns = [0, 1, 2, 3, 6]
        combined_tokens = [
            row[col_idx]
            for row in csv_lists
            for col_idx in target_columns
        ]

        next_token_id = config["start_token_id"]
        for token in combined_tokens:
            if token not in self.vocab:
                self.vocab[token] = next_token_id
                next_token_id += 1

        return csv_lists

    def save_vocab(self, config):
        with open(config["vocab_save_path"], 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            for token, token_id in self.vocab.items():
                writer.writerow([token, token_id])


if __name__ == '__main__':
    tokendict = Tokendict(config=config)  # 保持与类名一致
    csv_list = tokendict.load_csv_data(config=config)
    tokendict.save_vocab(config=config)
    print(csv_list)
