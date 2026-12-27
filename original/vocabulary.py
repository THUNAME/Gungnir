"""Word-level vocabulary shared by the original Gungnir model and tokenizer."""

import csv

from config import config


class TokenVocabulary:
    def __init__(self, config):
        self.config = config
        self.start_token_id = config["start_token_id"]
        self.token_to_id = {
            0: 0,
            1: 1,
            "START_TOKEN": 2,
            "END_TOKEN": 3,
            "UNSEED_TOKEN": 4,
            "PAD_TOKEN": 5,
        }

    def size(self):
        return len(self.token_to_id)

    def load_from_csv(self, csv_path):
        """Read a Population CSV and assign IDs to first-seen context tokens."""
        with open(csv_path, "r", encoding="utf-8") as data_file:
            reader = csv.reader(data_file)
            next(reader, None)  # skip header
            rows = [row for row in reader]

        next_token_id = self.start_token_id
        for row in rows:
            for col_idx in (0, 1, 2, 3, 6):
                token = row[col_idx]
                if token not in self.token_to_id:
                    self.token_to_id[token] = next_token_id
                    next_token_id += 1
        return rows

    def save(self, csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            for token, token_id in self.token_to_id.items():
                writer.writerow([token, token_id])


if __name__ == "__main__":
    vocabulary = TokenVocabulary(config=config)
    rows = vocabulary.load_from_csv(config["population_csv"])
    vocabulary.save(config["vocabulary_path"])
    print(rows)
