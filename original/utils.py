"""Shared prefix, masking, and formatting utilities."""

import ipaddress

import torch


def create_causal_mask(seq_len):
    return torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool),
        diagonal=1,
    )


def prefix_to_binary(cidr_prefix):
    """Return the leading prefix bits of an IPv6 CIDR string."""
    address, length_text = cidr_prefix.split("/")
    length = int(length_text)
    return format(int(ipaddress.IPv6Address(address)), "0128b")[:length]


def format_ipv6_address(hex_address):
    """Insert colons into a 32-hex-digit IPv6 address string."""
    return ":".join(hex_address[i:i + 4] for i in range(0, len(hex_address), 4))
