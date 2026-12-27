#!/usr/bin/env python3
"""正式链路 base16（4-bit nibble）生成器与在线微调训练器。"""
from __future__ import annotations

import json
import pickle
import sys
import threading
from collections import Counter
from pathlib import Path

import feedback_frp_pipeline as fp
import online_finetune_async_pipeline as online
from base16_encoding import PREFIX_ENCODING_BASE16, prefix_bits_to_tokens

BITS_PER_TOKEN = 4
BASE = 16
# 固定最大预测后缀长度：/64 - /32 = 32 bit = 8 个 base16 nibble token。
# 训练目标本身不再按绝对长度过滤；非 4-bit 对齐目标在训练/在线样本中向上补齐 0。
FIXED_MAX_PREDICTION_SUFFIX_BITS = 64 - 32
FIXED_MAX_PREDICTION_SUFFIX_TOKENS = FIXED_MAX_PREDICTION_SUFFIX_BITS // BITS_PER_TOKEN
CONTEXT_TOKEN_FIELDS = (
    (5, "active_type"),
    (2, "category"),
    (3, "sub_category"),
    (1, "org_name"),
    (0, "asnum"),
)
FIELD_OOV_TOKEN_KEYS = {
    "active_type": "OOV_ACTIVE_TYPE_TOKEN",
    "category": "OOV_CATEGORY_TOKEN",
    "sub_category": "OOV_SUBCATEGORY_TOKEN",
    "org_name": "OOV_ORG_TOKEN",
    "asnum": "OOV_AS_TOKEN",
}


def _field_oov_id(vocab: dict, field: str) -> int:
    key = FIELD_OOV_TOKEN_KEYS[field]
    if key in vocab:
        return vocab[key]
    # 兼容旧版 vocab：旧模型没有字段级 OOV token 时仍回退到共享 UNSEED_TOKEN。
    return vocab["UNSEED_TOKEN"]


def _build_vocab(dataset: Path, base: int = BASE) -> dict:
    special = {
        "START_TOKEN": base,
        "END_TOKEN": base + 1,
        "PAD_TOKEN": base + 2,
        **{key: base + 3 + offset for offset, key in enumerate(FIELD_OOV_TOKEN_KEYS.values())},
    }
    vocab = {index: index for index in range(base)}
    vocab.update(special)
    next_id = base + 3 + len(FIELD_OOV_TOKEN_KEYS)
    import csv
    with dataset.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for field in ["as", "org_name", "category", "sub_category", "active_type"]:
                token = row[field]
                if token not in vocab:
                    vocab[token] = next_id
                    next_id += 1
    return vocab


def load_base16_vocab(model_path: Path, dataset: Path | None = None) -> dict:
    vocab_path = model_path.parent / "vocab.pkl"
    if vocab_path.exists():
        return pickle.loads(vocab_path.read_bytes())
    if dataset is not None and dataset.exists():
        return _build_vocab(dataset)
    raise FileNotFoundError(f"找不到 base16 词表: {vocab_path}")


class Base16ModelGenerator:
    """nibble 生成器：每个 token 4 bit，按 BGP 上下文限制最大预测到 /64。"""

    def __init__(
        self, root: Path, model_path: Path, dataset: Path, device_name: str,
        batch_size: int, max_length: int, top_p: float, temperature: float, seed: int,
        use_kv_cache: bool = True,
    ) -> None:
        root = Path(root).resolve()
        sys.path.insert(0, str(root))
        import torch
        from model_v2 import TransformerModel

        self.torch = torch
        self.root = root
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.top_p = float(top_p)
        self.temperature = float(temperature)
        self.use_kv_cache = bool(use_kv_cache)
        if self.batch_size <= 0 or self.max_length < 2:
            raise ValueError("base16 batch_size 必须为正，max_length 至少为 2")
        self.device = torch.device(
            "cuda" if device_name == "auto" and torch.cuda.is_available()
            else "cpu" if device_name == "auto" else device_name
        )
        torch.manual_seed(seed)
        model_path = Path(model_path)
        rope_base = 10000.0
        config_path = model_path.parent / "config.json"
        if config_path.exists():
            model_config = json.loads(config_path.read_text(encoding="utf-8"))
            model_prefix_encoding = model_config.get("routing_prefix_encoding")
            if model_prefix_encoding != PREFIX_ENCODING_BASE16:
                raise ValueError(
                    f"模型 {model_path} 的 routing_prefix_encoding={model_prefix_encoding!r} "
                    f"与当前统一 base16 token 编码 {PREFIX_ENCODING_BASE16!r} 不兼容，请用新编码重训"
                )
            model_positional_encoding = model_config.get("positional_encoding")
            if model_positional_encoding != "rope":
                raise ValueError(
                    f"模型 {model_path} 的 positional_encoding={model_positional_encoding!r} "
                    f"不是 rope，请用 RoPE 模型重训"
                )
            rope_base = float(model_config.get("rope_base", rope_base))
        self.vocab = load_base16_vocab(model_path, Path(dataset) if dataset else None)
        try:
            state = torch.load(str(model_path), map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(str(model_path), map_location=self.device)
        fc_weight = state.get("fc.weight") if hasattr(state, "get") else None
        output_size = int(fc_weight.shape[0]) if fc_weight is not None else len(self.vocab)
        self.model = TransformerModel(
            len(self.vocab), 128, 8, 6, output_size, device=self.device,
            use_rope=True, rope_base=rope_base,
        ).to(self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.start_id = self.vocab["START_TOKEN"]
        self.end_id = self.vocab["END_TOKEN"]
        self.pad_id = self.vocab["PAD_TOKEN"]
        self.unseed_id = _field_oov_id(self.vocab, "asnum")
        self.allowed = torch.zeros(len(self.vocab), dtype=torch.bool, device=self.device)
        self.allowed[:BASE] = True
        self.allowed[self.end_id] = True
        self._online_lock = threading.RLock()
        self._online_version = 0
        self._online_usage = Counter()
        self.last_generation_version = 0
        self._decode_stats = Counter()
        self._allowed_ids = list(range(BASE)) + [self.end_id]
        self._allowed_ids_tensor = torch.tensor(
            self._allowed_ids, dtype=torch.long, device=self.device
        )
        self._fc_weight = self.model.fc.weight.index_select(
            0, self._allowed_ids_tensor
        ).contiguous()
        self._fc_bias = (
            self.model.fc.bias.index_select(0, self._allowed_ids_tensor).contiguous()
            if self.model.fc.bias is not None else None
        )
        self._context_cache: dict[int, tuple] = {}

    def tokenize(self, row, vocab=None) -> list[int]:
        vocab = self.vocab if vocab is None else vocab
        # 与 Gungnir tokenize_test_data 顺序一致：active_type, category, sub_category, org_name, asnum
        tokens = [
            vocab[value] if value in vocab else _field_oov_id(vocab, field)
            for index, field in CONTEXT_TOKEN_FIELDS
            for value in (row[index],)
        ]
        tokens.extend(prefix_bits_to_tokens(row[4], BITS_PER_TOKEN))
        return tokens

    def _sample(self, logits):
        torch = self.torch
        if logits.size(-1) != len(self._allowed_ids):
            logits = logits.index_select(1, self._allowed_ids_tensor)
        probabilities = torch.softmax(logits.float() / self.temperature, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probabilities, dim=-1, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumulative - sorted_probs) > self.top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        selected = torch.multinomial(sorted_probs, 1)
        selected_probs = sorted_probs.gather(1, selected).clamp_min(1e-45)
        selected_cols = sorted_indices.gather(1, selected)
        tokens = self._allowed_ids_tensor[selected_cols]
        return tokens, selected_probs.log().squeeze(1)

    def _decode(
        self, generated: list[int], context: fp.BGPContext, log_prior: float,
        bgp_int: int | None = None, bgp_len: int | None = None,
    ):
        symbol_count = 0
        suffix_value = 0
        for token in generated:
            if token == self.end_id:
                break
            if token < 0 or token >= BASE:
                self._decode_stats["decode_invalid"] += 1
                return None
            suffix_value = (suffix_value << BITS_PER_TOKEN) | token
            symbol_count += 1
        if bgp_len is None:
            bgp_len = context.bgp.prefixlen
        prefix_len = bgp_len + symbol_count * BITS_PER_TOKEN
        if prefix_len < bgp_len or prefix_len > 128:
            return None
        if prefix_len == 0:
            network = fp.IPv6Network((0, 0))
        else:
            if bgp_int is None:
                bgp_int = int(context.bgp.network_address)
            address = bgp_int | (suffix_value << (128 - prefix_len))
            network = fp.IPv6Network((address, prefix_len))
        if symbol_count == 0:
            self._decode_stats["decode_zero_suffix"] += 1
        return fp.Candidate(context, network, log_prior)

    def _get_context_entry(self, context: fp.BGPContext):
        key_id = id(context)
        entry = self._context_cache.get(key_id)
        if entry is not None and entry[0] is context:
            return entry
        key = context.key
        tokens = self.tokenize(context.model_row(), self.vocab)
        sequence_rev = self.torch.tensor(
            [self.start_id, *tokens][::-1], dtype=self.torch.long
        )
        bgp_len = context.bgp.prefixlen
        bgp_int = int(context.bgp.network_address)
        physical_cap = max(0, (128 - bgp_len) // BITS_PER_TOKEN)
        cap_tokens = min(FIXED_MAX_PREDICTION_SUFFIX_TOKENS, physical_cap)
        entry = (context, key, sequence_rev, bgp_int, bgp_len, cap_tokens)
        self._context_cache[key_id] = entry
        return entry

    def _generate_impl(self, contexts: list[fp.BGPContext], count_per_context: int):
        entries = [self._get_context_entry(context) for context in contexts]
        output = {entry[1]: [] for entry in entries}
        if count_per_context <= 0:
            return output
        from torch.nn.utils.rnn import pad_sequence
        from kv_incremental import prefill_causal, incremental_step

        expanded = [entry for entry in entries for _ in range(count_per_context)]
        expanded.sort(key=lambda entry: (entry[2].numel(), entry[5]))
        with self.torch.no_grad():
            for offset in range(0, len(expanded), self.batch_size):
                batch_entries = expanded[offset:offset + self.batch_size]
                padded = pad_sequence(
                    [entry[2] for entry in batch_entries],
                    batch_first=True, padding_value=self.pad_id,
                ).flip(1).to(self.device)
                initial_width = padded.size(1)
                padding_mask = padded == self.pad_id
                batch_caps = [entry[5] for entry in batch_entries]
                cap_tensor = self.torch.tensor(batch_caps, dtype=self.torch.long, device=self.device)
                finished = cap_tensor <= 0
                max_steps = max(1, max(batch_caps))
                logits, cache = prefill_causal(
                    self.model, padded, padding_mask, max_steps,
                    output_weight=self._fc_weight, output_bias=self._fc_bias,
                )
                generated_columns = []
                previous_tokens = None
                log_priors = self.torch.zeros(len(batch_entries), device=self.device)
                for step in range(max_steps):
                    if step > 0:
                        logits = incremental_step(
                            self.model, cache, previous_tokens, initial_width + step - 1,
                            output_weight=self._fc_weight, output_bias=self._fc_bias,
                        )
                    next_tokens, selected_log_probs = self._sample(logits)
                    force_end = finished | (step >= cap_tensor)
                    next_tokens = self.torch.where(
                        force_end.unsqueeze(1),
                        self.torch.full_like(next_tokens, self.end_id),
                        next_tokens,
                    )
                    log_priors += selected_log_probs * (~force_end).float()
                    generated_columns.append(next_tokens)
                    previous_tokens = next_tokens.squeeze(1)
                    was_active = ~force_end
                    hit_end = next_tokens.squeeze(1) == self.end_id
                    finished |= was_active & (hit_end | (step + 1 >= cap_tensor))
                    if bool(finished.all()):
                        break
                generated = self.torch.stack(generated_columns, dim=1).squeeze(-1).cpu().tolist()
                for row_idx, entry in enumerate(batch_entries):
                    candidate = self._decode(
                        generated[row_idx], entry[0], float(log_priors[row_idx]),
                        bgp_int=entry[3], bgp_len=entry[4],
                    )
                    if candidate is not None:
                        output[entry[1]].append(candidate)
        return output

    def generate(self, contexts, count_per_context):
        with self._online_lock:
            self.last_generation_version = self._online_version
            self._online_usage[str(self._online_version)] += 1
            return self._generate_impl(contexts, count_per_context)

    def pop_decode_stats(self) -> dict[str, int]:
        values = dict(self._decode_stats)
        self._decode_stats.clear()
        return values

    def online_generation_summary(self) -> dict:
        with self._online_lock:
            return {
                "last_generation_version": self.last_generation_version,
                "generation_calls_by_version": dict(self._online_usage),
            }


class Base16ModelTrainer(online.ModelTrainer):
    """确认样本按 nibble 向上补零对齐后在线微调；目标绝对长度不设 /64 限制。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._padded_non_nibble = 0
        self._skipped_over_128 = 0
        self._skipped_by_reason = Counter()

    def build_sample(self, context: fp.BGPContext, network: fp.IPv6Network) -> online.TrainingSample:
        network = fp.canonical_network(network)
        if not network.subnet_of(context.bgp):
            raise ValueError(f"确认 FRP 不属于 BGP: {network} / {context.bgp}")
        context_tokens = self.tokenize(context.model_row(), self.vocab)
        full_bits = format(int(network.network_address), "0128b")[:network.prefixlen]
        suffix = full_bits[len(context.bgp_bits):]
        pad_bits = (-len(suffix)) % BITS_PER_TOKEN
        if pad_bits:
            suffix = suffix + ("0" * pad_bits)
        if len(context.bgp_bits) + len(suffix) > 128:
            raise ValueError(f"补齐后超过 /128: {network} / {context.bgp}")
        symbols = [int(suffix[idx:idx + BITS_PER_TOKEN], 2) for idx in range(0, len(suffix), BITS_PER_TOKEN)]
        tokens = (
            self.vocab["START_TOKEN"], *context_tokens,
            *symbols, self.vocab["END_TOKEN"],
        )
        return online.TrainingSample(
            context_key=context.key,
            confirmed=str(network),
            tokens=tuple(tokens),
            context_length=len(context_tokens),
            target_length=len(symbols) + 1,
        )

    def submit(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        network = fp.canonical_network(network)
        suffix_bits = network.prefixlen - context.bgp.prefixlen
        reason = None
        if suffix_bits < self.config.min_suffix_bits:
            reason = "short_suffix"
        else:
            padded_abs = context.bgp.prefixlen + ((suffix_bits + BITS_PER_TOKEN - 1) // BITS_PER_TOKEN) * BITS_PER_TOKEN
            if padded_abs > 128:
                reason = "over_128"
        if reason is not None:
            with self._submit_lock:
                if not self._accepting:
                    return False
                if reason == "short_suffix":
                    self._skipped_short_suffix += 1
                elif reason == "over_128":
                    self._skipped_over_128 += 1
                self._skipped_by_suffix_bits[suffix_bits] += 1
                self._skipped_by_reason[reason] += 1
                cumulative = self._skipped_short_suffix + self._skipped_over_128
            self._emit(
                "confirmation_skipped", context=context.key, confirmed=str(network),
                suffix_bits=suffix_bits, reason=reason,
                min_suffix_bits=self.config.min_suffix_bits,
                cumulative_skipped=cumulative,
            )
            return False
        if suffix_bits % BITS_PER_TOKEN != 0:
            with self._submit_lock:
                self._padded_non_nibble += 1
        return super().submit(context, network)

    def summary(self) -> dict:
        summary = super().summary()
        summary["padded_non_nibble_confirmations"] = self._padded_non_nibble
        summary["skipped_over_128_confirmations"] = self._skipped_over_128
        summary["skipped_by_reason"] = dict(self._skipped_by_reason)
        return summary
