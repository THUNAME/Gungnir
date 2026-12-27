# Gungnir: Original and Optimized IPv6 FRP Discovery Pipelines

**English** | [简体中文](README.zh.md)

This repository contains two generations of the Gungnir framework for discovering IPv6 Fully Responsive Prefixes (FRPs):

- **`original/`** — the ICNP 2025 reference implementation (pre-optimization baseline): word-level context vocabulary, sinusoidal positional encoding, autoregressive prefix generation, and trap probing with granularity correction.
- **`optimized/`** — the optimized experimental pipeline: base16 nibble tokenization with RoPE, asynchronous early-stop ZMapv6 probing, online feedback, online fine-tuning, partial refinement, a granularity-correction switch, and the Top-p experiment runner.

Both directories are self-contained: each includes its own model weights, vocabulary/data files, and entry points.

## Repository layout

```text
.
├── README.md / README.zh.md
├── .gitignore / .gitattributes
├── docs/figures/                     # selected figures from the paper (English labels)
├── original/                         # ICNP 2025 original Gungnir (pre-optimization)
│   ├── Config.py                     # relative-path defaults (run from original/)
│   ├── Tokendict.py                  # 260-entry word-level vocabulary
│   ├── Dataset.py / Environment.py / Tools.py / load_data.py
│   ├── model_v2.py                   # sinusoidal positional encoding Transformer
│   ├── inference_v3.py / Strategy.py # autoregressive FRP generation
│   ├── make_Prediction.py / train.py
│   ├── make_Population/              # Population CSV builder
│   ├── adaptive_probe.py / ipv6_bulk_zmap_scan_nibble.py / zmapv6_runtime.py
│   ├── trap_det/trap.py              # 16/16 FRP confirmation + granularity correction
│   ├── tools/                        # shortest-prefix filter, MRT -> pyasn dat builder
│   ├── run_week.sh                   # portable generation + probing orchestration
│   ├── requirements.txt
│   ├── vocab_Gungnir.csv
│   ├── model/Gungnir.pth             # original trained model (260-token vocab)
│   ├── data/
│   │   ├── Population_Gungnir_sample.csv   # compact synthetic CSV preserving the 260-token vocab
│   │   ├── as_org_category.csv             # synthetic AS lookup placeholder (documentation ASNs)
│   │   ├── latestv6.dat                    # synthetic pyasn BGP DB placeholder (16 doc prefixes)
│   │   ├── routingprefix.txt               # 100 synthetic placeholder "<cidr>\t<asn>" lines
│   │   └── FRPseed/ICMPv6.txt              # 5,000 synthetic placeholder seed prefixes
│   └── Prediction/Target_ICMPv6.csv        # 256-row synthetic target context CSV
└── optimized/                        # optimized base16 + RoPE online pipeline
    ├── base16_encoding.py / base16_runtime.py
    ├── base16_online_pipeline.py     # online feedback + fine-tuning entry point
    ├── base16_gate.py                # offline generation smoke gate (no probes)
    ├── async_feedback_frp_pipeline.py
    ├── online_finetune_async_pipeline.py
    ├── feedback_frp_pipeline.py
    ├── early_stop_prober.py
    ├── candidate_trace.py / kv_incremental.py
    ├── run_base16_online_pipeline.sh # single-run wrapper
    ├── run_top_p_series.sh           # Top-p series runner
    ├── requirements.txt
    ├── Gungnir/
    │   ├── model_v2.py               # RoPE Transformer (shared with original weights layout)
    │   ├── adaptive_probe.py / zmapv6_runtime.py
    │   └── data/latestv6.dat         # synthetic pyasn placeholder database
    ├── model/
    │   ├── Gungnir.pth               # optimized base16 + RoPE model
    │   ├── config.json / vocab.pkl / training_history.jsonl
    ├── data/Target_ICMPv6_latest.csv # 256-row synthetic target context CSV
    └── results/ICMPv6-top-p-20261224/metrics.json
```

## Version comparison

| Item | `original/` (ICNP 2025) | `optimized/` |
|---|---|---|
| Prefix encoding | Word-level binary tokens `0` / `1`, one token per bit | base16 nibble tokens (`4` bits/token) |
| Context vocabulary | 260 entries (synthetic sample CSV preserves the exact token order) | Self-contained `model/vocab.pkl` with field-level OOV tokens |
| Position encoding | Sinusoidal positional encoding | RoPE (`rope_base=10000`) |
| Generation | `top_p=0.6`, `max_length=20`, 50 samples per context | `max_length=9`, Top-p series, KV-cache incremental decoding, no fixed raw budget |
| Feedback loop | None (single-pass generation + scan) | Asynchronous online feedback + online fine-tuning + partial refine |
| Probing | `trap_det/trap.py` (16/16 confirmation, granularity correction) | Early-stop batch ZMapv6 prober; granularity correction switchable |
| Granularity correction | Always enabled | Enabled by default; disable with `GRANULARITY_CORRECTION=0` |
| Default target | `Prediction/Target_ICMPv6.csv` | `data/Target_ICMPv6_latest.csv` |
| Model file | `original/model/Gungnir.pth` | `optimized/model/Gungnir.pth` |

## Data notice

All IPv6 prefixes, BGP contexts, seed prefixes, routing prefixes, pyasn database entries, and AS lookup entries shipped in this repository are **synthetic placeholders** built from RFC 3849 documentation space (`2001:db8::/32`), RFC 5398 documentation ASNs (`64496-64511`), and placeholder labels. No real host IPv6 addresses, credentials, or measurement data are included. The bundled files are for smoke tests and format demonstration only; replace them with your own authorized data before running real scans or reproducing paper results. Model weights and the 260-token vocabulary labels are kept unchanged for checkpoint compatibility (vocabulary labels are public AS-registry metadata).

## Key paper figures

Selected figures from the Gungnir manuscript, shown in English by default. The full paper contains additional measurement and appendix figures.

### Framework and method

![Overview of Gungnir](docs/figures/overview.png)

*Overview of Gungnir: semantic learning, prefix inference, online scanning, and the feedback loop that uses verified FRPs and corrected prefix lengths for spatial suppression and parameter adaptation.*

![Semantic learning process and model architecture](docs/figures/semantic_learning.png)

*Semantic learning process and model architecture: the autoregressive Transformer learns the joint distribution of FRP pattern tokens conditioned on protocol, routing prefix, AS, organization, and business category.*

![Prefix inference framework](docs/figures/prefix_inference.png)

*Prefix inference framework: overall inference pipeline (top) and the token-by-token Top-p decision procedure (bottom).*

![Granularity correction](docs/figures/granularity_correction.png)

*Granularity correction: probing the predicted prefix at progressively corrected lengths until the true FRP granularity is determined.*

### Optimized online pipeline

![Execution timelines without and with pipelining](docs/figures/online_pipeline.png)

*Execution timelines without and with the optimized online pipeline. Overlapping generation, probing/confirmation, correction, and feedback stages reduces the makespan from T_seq to T_pipe.*

### Evaluation highlights

![ICMPv6 coverage versus nominal probing budget](docs/figures/icmpv6_budget_correction.png)

*Probing coverage on ICMPv6 versus nominal probing budget (in 10^6 16-packet units) for Top-p = 0.80/0.85/0.90/0.95 with and without granularity correction.*

![Coverage versus nominal probing budget on four protocols](docs/figures/multiprotocol_overview.png)

*Coverage versus nominal probing budget on ICMPv6, TCP/22, TCP/80, and TCP/443 for Gungnir, Luori, and MAPD at B_prefix = 10, 30, and 50 (after filtering and shortest-covering de-duplication).*

![Training loss curves for positional encodings](docs/figures/positional_encoding_loss.png)

*Training loss curves during semantic learning with no positional encoding, Rotary PE (RoPE), and Sinusoidal PE.*

## Environment requirements

- Linux host with IPv6 connectivity and a configured IPv6 source address on the probing interface
- Python 3.8+ (verified with Python 3.8 and PyTorch 2.1.2)
- `torch>=2.0`, `pyasn>=1.6`; `original/` additionally needs `numpy` and `pandas`
- ZMapv6 build with `icmp6_echoscan`, `ipv6_tcp_synscan`, and `ipv6_dns`
- root or password-free `sudo -n` for ZMap raw-socket access

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r optimized/requirements.txt   # torch>=2.0, pyasn>=1.6
pip install -r original/requirements.txt    # adds numpy, pandas
```

Check machine-specific settings before scanning:

```bash
export PYTHON=/path/to/python
export LOCAL_IPV6="<your-ipv6-address>"     # IPv6 address bound to INTERFACE
export INTERFACE=eth0
export ZMAP_PATH=/usr/local/bin/zmap        # also accepted: GUNGNIR_ZMAP_PATH
export DEVICE=cuda:0                        # cuda:0, cuda:1, auto, or cpu
ip -6 addr show dev "$INTERFACE" | grep 'inet6'
sudo -n true && echo "sudo ok"
zmap --version
```

## Optimized pipeline (`optimized/`)

### Quick start

The offline gate checks generation quality without sending probe packets:

```bash
"$PYTHON" optimized/base16_gate.py \
  --model optimized/model/Gungnir.pth \
  --input optimized/data/Target_ICMPv6_latest.csv \
  --output logs/gate_ICMPv6_top080.json \
  --limit 32 --samples 16 --top-p 0.80 --device "$DEVICE"
```

Run the four Top-p groups sequentially (granularity correction enabled by default):

```bash
export LOCAL_IPV6="<your-ipv6-address>" INTERFACE=eth0 ZMAP_PATH=/usr/local/bin/zmap DEVICE=cuda:0
bash optimized/run_top_p_series.sh
```

The paired ablation without granularity correction:

```bash
GRANULARITY_CORRECTION=0 bash optimized/run_top_p_series.sh
```

Override defaults with environment variables, for example:

```bash
TOP_P_VALUES="0.80 0.85 0.90 0.95" \
PROTOCOL=ICMPv6 \
GRANULARITY_CORRECTION=1 \
RUN_TIMEOUT_SECONDS=86400 \
bash optimized/run_top_p_series.sh
```

Outputs are written under `optimized/online-results/ICMPv6/` and `optimized/logs/ICMPv6/` (both gitignored). Each completed run directory contains `summary.json`, `events.jsonl`, `online_finetune/online_finetune.jsonl`, and `generated/` / `zmap/` working files. The series script skips groups whose `summary.json` has `complete == true` and refuses to append to an existing incomplete run directory.

To run a single group manually:

```bash
LOCAL_IPV6="$LOCAL_IPV6" INTERFACE="$INTERFACE" ZMAP_PATH="$ZMAP_PATH" \
TOP_P=0.80 RUN_ID=online-base16-hexrope-top080-partial-refine-b50-feedback \
OUTPUT_ROOT="$PWD/optimized/online-results/ICMPv6" DEVICE="$DEVICE" \
INPUT="$PWD/optimized/data/Target_ICMPv6_latest.csv" GRANULARITY_CORRECTION=1 \
bash optimized/run_base16_online_pipeline.sh
```

### Fixed experimental settings

| Component | Parameter | Value |
|---|---|---|
| Model | Encoding / positional encoding | base16 nibble + RoPE (`rope_base=10000`) |
| Model input | Max length | `9` |
| Sampling | Top-p | **0.80 / 0.85 / 0.90 / 0.95** (baseline `0.98`) |
| Sampling | Temperature / seed | `1.0` / `0` |
| Budget | Per-BGP unique candidates `B` | `50` |
| Budget | Max generation attempts `A` | `150` (`--no-fixed-raw-budget`) |
| Generation | Batch / group size | `1024` / `1024`; KV cache on; decode dedup off |
| Online feedback | Fine-tuning | batch `20`, lr `1e-5`, steps `1`, grad clip `1.0`, flush partial, no checkpoints, min suffix bits `1` |
| Granularity correction | Switch | enabled by default; disable with `GRANULARITY_CORRECTION=0` |
| Partial refine | Settings | min hits `1`, depth `4`, children `2`, per-BGP budget units `8`, global `1024`, fullscan `1024`, max suffix bits `8` |
| Scanning | Protocol / threshold | ZMapv6 mixed scan (`icmp6_echoscan` for ICMPv6), response threshold `1.0`, workers `2`, cooldown `2.0 s` |
| Scanning | Rate | `10 Mbps` / `48 B` per packet -> batch rate `26041 pps`; `bgp-rate=10`, `as-rate=0` |
| Scanning | Limits | `scan-batch-candidates=100000`, `queue-capacity=200000`, `scan-max-wait=20 s`, `max-idle-passes=16` |

Override `SCAN_BANDWIDTH_MBPS` or `BATCH_RATE` if the host bandwidth or packet size differs. Only a 256-row synthetic placeholder ICMPv6 context CSV is bundled. For real experiments replace `optimized/data/Target_ICMPv6_latest.csv` (or pass `INPUT`) with your authorized context CSV; for other protocols place `Target_<PROTOCOL>_latest.csv` under `optimized/data/` and set `PROTOCOL=ICMPv6`, `TCP80`, `TCP443`, `TCP22`, or `UDP53`.

### Output metrics and cost accounting

`summary.json` is the authoritative per-run summary. Important fields:

- `complete`, `contexts`, `confirmed_frps`
- `totals.generated` / `totals.generation_attempts` — unique candidates and raw generation attempts
- `totals.scanner_probes` — actual probe packets sent
- `totals.candidate_probe_packets`, `totals.correction_probe_packets`, `totals.partial_refine_probe_packets`
- `totals.screen_jobs`, `correction_jobs`, `partial_refine_jobs_scanned`, `scanned_jobs`
- `totals.zmap_batches`, `totals.probe_batch_calls`, `timing_seconds`
- `online_finetune` — update rounds, training samples, skipped short-suffix confirmations

**Cost reporting convention:** always report probe cost in both units:

1. actual probe packets: `totals.scanner_probes`;
2. 16-packet budget units: `scanner_probes / 16` (e.g. `16` packets = `1` budget unit).

Do not mix actual probe packets with nominal candidate/task counts.

### Archived ICMPv6 Top-p summary (`optimized/results/ICMPv6-top-p-20261224/metrics.json`)

These archived full-network runs used 270,262 real contexts, `B=50`, `A=150`, `T=1.0`, granularity correction enabled; only the numeric metrics summary is stored here (the bundled target CSV is a synthetic placeholder and is not the input of these runs).

| Top-p | Confirmed FRPs | Unique generated | Generation attempts | Actual probe packets | 16-packet budget units | Total time (s) | Online updates |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 13,706 | 3,444,844 | 39,144,034 | 4,240,235 | 265,014.6875 | 5,313.58 | 370 |
| 0.85 | 14,880 | 5,012,216 | 38,673,083 | 5,894,542 | 368,408.875 | 5,376.27 | 427 |
| 0.90 | 16,157 | 6,160,363 | 38,291,618 | 7,182,421 | 448,901.3125 | 5,482.93 | 492 |
| 0.95 | 22,320 | 11,005,985 | 35,164,027 | 12,606,401 | 787,900.0625 | 5,663.40 | 810 |

## Original pipeline (`original/`)

### Included inputs

- `model/Gungnir.pth`: original model weights (260-token vocabulary, sinusoidal Transformer).
- `data/Population_Gungnir_sample.csv`: compact synthetic placeholder CSV (51 rows) that `Tokendict.load_csv_data` turns into the exact 260-token vocabulary/ID mapping required by the checkpoint.
- `Prediction/Target_ICMPv6.csv`: 256-row synthetic placeholder ICMPv6 context CSV accepted by `Strategy.py`.
- `data/latestv6.dat` and `data/as_org_category.csv`: synthetic pyasn/AS lookup placeholders covering the documentation prefixes and ASNs.
- `data/FRPseed/ICMPv6.txt`: 5,000 synthetic placeholder seed prefixes under `2001:db8::/32`.
- `data/routingprefix.txt`: 100 synthetic placeholder `"<ipv6/cidr>\t<asn>"` lines for `make_Prediction.py`.

The full real `Population_Gungnir.csv` (2.8 GB), full FRP seed list (377 MB), full BGP database, and full network target/routing inputs are not bundled. The bundled placeholders are sufficient for format checks and smoke tests only; replace them with your own authorized data for production runs (or skip regeneration of the target CSV and pass your real target CSV to `Strategy.py`).

### Quick start

Run the commands from `original/` so relative paths in `Config.py` resolve:

```bash
cd original
```

Optional: build a target CSV from routing prefixes (the 100-line sample yields 100 rows):

```bash
"$PYTHON" make_Prediction.py --target_type ICMPv6 \
  --seedfile data/FRPseed/ICMPv6.txt \
  --routingprefix_file data/routingprefix.txt \
  --Prediction_path /tmp/Target_demo.csv
```

Generate candidate FRPs from a small smoke target (2 rows, 50 samples each):

```bash
head -n 2 Prediction/Target_ICMPv6.csv > /tmp/Target_smoke.csv
: > /tmp/PredictionFRP_smoke.txt
"$PYTHON" Strategy.py --target_type ICMPv6 \
  --seedfile data/FRPseed/ICMPv6.txt \
  --Prediction_path /tmp/Target_smoke.csv \
  --genarate_FRP_path /tmp/PredictionFRP_smoke.txt
```

For a full real run, replace the synthetic input with your authorized target CSV, point `--Prediction_path` to it, clear the output file first (`Strategy.py` appends), and increase runtime expectations (the archived full protocol run used 271,287 contexts x 50 samples).

Probe candidate prefixes and run granularity correction:

```bash
"$PYTHON" trap_det/trap.py \
  --predict_path /tmp/PredictionFRP_smoke.txt \
  --bgp-dat data/latestv6.dat \
  --local_ipv6 "$LOCAL_IPV6" \
  --generated_folder /tmp/gungnir/generated \
  --zmap_folder /tmp/gungnir/zmap \
  --outputfrp /tmp/gungnir/confirmed.txt \
  --protocol icmp \
  --response-threshold 1.0 \
  --no-early-stop \
  --batch-rate 0 \
  --bgp-rate 10 \
  --as-rate 0 \
  --batch-targets 0
```

`--response-threshold 1.0 --no-early-stop` reproduces the paper's 16/16 probe accounting. `trap_det/trap.py` accepts `GUNGNIR_ZMAP_PATH` (default `zmap`) and invokes it via `sudo -n`.

Optional end-to-end orchestration (generation -> probing -> shortest-prefix filtering -> publication):

```bash
LOCAL_IPV6="$LOCAL_IPV6" INTERFACE="$INTERFACE" \
PROTOCOLS="ICMPv6" PYTHON="$PYTHON" \
ZMAP_PATH="$ZMAP_PATH" \
bash run_week.sh
```

`run_week.sh` stores run artifacts under `original/results/<run_id>/` and publishes final prefixes under `original/published/<proto>/` by default. Other protocols require their own `data/FRPseed/<proto>.txt`, routing prefixes, and lookup inputs.

## Notes and troubleshooting

- **`LOCAL_IPV6` mismatch:** the scripts check `ip -6 addr show dev "$INTERFACE"` for `inet6 $LOCAL_IPV6/`; a mismatch aborts before sending probes.
- **`sudo -n` failure:** configure passwordless sudo for ZMap, or run as root.
- **Missing `zmap`:** install a ZMap build with IPv6 modules, or set `ZMAP_PATH` (optimized) / `GUNGNIR_ZMAP_PATH` (original, also accepted by `zmapv6_runtime.py`). `GUNGNIR_GATEWAY_MAC` is optional for hosts that need an explicit gateway MAC.
- **Granularity-correction ablation:** compare `GRANULARITY_CORRECTION=1` (default) with `GRANULARITY_CORRECTION=0` under identical Top-p, budget, model, and input. In the no-correction arm, a candidate passing the 16/16 check is confirmed at its predicted prefix length without upward parent probing; summary records `granularity_correction.enabled`, `direct_confirmations`, `correction_jobs`, and `correction_probe_packets`.
- **Training data:** `optimized/` does not need the training CSV because `model/vocab.pkl` is bundled; set `DATASET=/path/to/Population_Gungnir_base16.csv` only if rebuilding the vocabulary or retraining. `original/` uses the compact synthetic `data/Population_Gungnir_sample.csv` only to rebuild its vocabulary.
- **Model config:** `optimized/model/config.json` keeps only relative provenance paths; runtime validation requires `routing_prefix_encoding = base16_nibble_right_pad_v1`, `positional_encoding = rope`, and `rope_base`.

Only probe networks you are authorized to measure.

## Citation

Gungnir, Luori (conference version), and its journal extension (IEEE Transactions on Networking 2026) are a series of our research work on IPv6 Fully Responsive Prefix (FRP) discovery. If these works are helpful to your research, you are welcome to cite them and follow our ongoing work in this series.

```
@inproceedings{Wei2025gungnir,
  title = {Gungnir: Autoregressive Model for Unified Generation of IPv6 Fully Responsive Prefixes},
  author = {Wei, Chentian and Liu, Ying and He, Lin and Cheng, Daguo and Zhou, Jiasheng},
  booktitle = {Proceedings of the 33rd IEEE International Conference on Network Protocols (ICNP 2025)},
  year = {2025},
  pages = {},
  doi = {},
  address = {Seoul, South Korea},
  date = {September 22-25},
}
```

```
@INPROCEEDINGS{cheng2024luori,
  author={Cheng, Daguo and He, Lin and Wei, Chentian and Yin, Qilei and Jin, Boran and Wang, Zhaoan and Pan, Xiaoteng and Zhou, Sixu and Liu, Ying and Zhang, Shenglin and Tan, Fuchao and Liu, Wenmao},
  booktitle={2024 IEEE 32nd International Conference on Network Protocols (ICNP)},
  title={Luori: Active Probing and Evaluation of Internet-Wide IPv6 Fully Responsive Prefixes},
  year={2024},
  volume={},
  number={},
  pages={1-12},
  keywords={Protocols;Current measurement;Internet;Transforms;Routing;Optimization;IPv6;fully responsive prefix;active probing},
  doi={10.1109/ICNP61940.2024.10858548}}
```

```
@ARTICLE{11616620,
  author={He, Lin and Wei, Chentian and Cheng, Daguo and Yin, Qilei and Jin, Boran and Wang, Zhaoan and Pan, Xiaoteng and Zhou, Sixu and Liu, Ying and Zhang, Shenglin and Tan, Fuchao and Liu, Wenmao},
  journal={IEEE Transactions on Networking},
  title={Do Not Fall Into the Trap: Efficiently Discovering IPv6 Fully Responsive Prefixes in the Wild},
  year={2026},
  volume={34},
  number={},
  pages={6364-6379},
  keywords={Probes;Internet;Seeds (agriculture);Trees (botanical);Vegetation;Measurement;Ports (computers);Pediatrics;Conferences;Routing;IPv6;fully responsive prefix;active probing},
  doi={10.1109/TON.2026.3715537}}
```
