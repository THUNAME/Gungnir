"""Prefix bookkeeping used to filter already-known and FRP seed prefixes."""

import ipaddress

from config import config


class PrefixEnvironment:
    """Track known FRP seed prefixes in binary form."""

    def __init__(self, config):
        self.frp_prefixes = set()
        self.known_prefixes = set()
        seed_file = config["seed_file"]
        try:
            with open(seed_file, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    address, length_text = line.rsplit("/", 1)
                    length = int(length_text)
                    binary = format(int(ipaddress.IPv6Address(address)), "0128b")
                    prefix_bits = binary[:length]
                    self.frp_prefixes.add(prefix_bits)
                    self.known_prefixes.add(prefix_bits)
        except Exception as exc:
            raise RuntimeError(f"Failed to read FRP seed file {seed_file}: {exc}") from exc

    def is_subset_of_known(self, prefix_bits):
        for idx in range(len(prefix_bits) + 1):
            if prefix_bits[:idx] in self.known_prefixes:
                return True
        return False

    def is_checked(self, prefix_bits):
        return prefix_bits in self.known_prefixes or self.is_known_frp(prefix_bits)

    def is_known_frp(self, prefix_bits):
        for idx in range(len(prefix_bits) + 1):
            if prefix_bits[:idx] in self.frp_prefixes:
                return True
        return False

    def add_frp(self, prefix_bits):
        self.frp_prefixes.add(prefix_bits)
        self.known_prefixes.add(prefix_bits)

    def add_known_binary(self, prefix_bits):
        self.known_prefixes.add(prefix_bits)

    def add_known_prefix(self, cidr):
        address, length_text = cidr.rsplit("/", 1)
        length = int(length_text)
        binary = format(int(ipaddress.IPv6Address(address)), "0128b")
        self.known_prefixes.add(binary[:length])

    def is_legal(self, cidr):
        if cidr is None:
            return False
        address, length_text = cidr.rsplit("/", 1)
        length = int(length_text)
        binary = format(int(ipaddress.IPv6Address(address)), "0128b")
        return not self.is_checked(binary[:length])


if __name__ == "__main__":
    environment = PrefixEnvironment(config)
    print(environment.frp_prefixes)
