# Paper Experimental Data and Settings

This directory packages the quantitative data and hyper-parameter settings behind the current
manuscript evaluation (`major1017.tex`, snapshot commit `8fde1ee`) so that every evaluation table
and the core figures can be re-checked and regenerated without access to private measurement data.

Only **aggregate metrics and public registry metadata** are shipped. Raw IPv6 prefix lists,
FRP-watcher observations, ZMap outputs, target BGP contexts, host addresses, and credentials are
intentionally excluded. Consequently:

- **Fully reproducible from this package:** all paper evaluation tables/figures that are built from
  aggregate counts and costs (encoding granularity, ICMPv6 Top-p sweep, four-protocol coverage,
  probing efficiency, runtime stage averages, granularity-correction noise model, active-type
  fingerprint distribution), plus the binary/base4/base16 training-loss curve.
- **Not reproducible end-to-end from this package:** re-running filtering from raw confirmed
  prefixes, live probing, or the legacy positional-encoding/dataset-comparison experiments whose
  source artifacts no longer exist in the workspace (see Known discrepancies).

## Layout

```text
experiments/
├── README.md
├── settings.json                       # verified settings + paper-reported values + discrepancies
├── requirements.txt                    # matplotlib for plot scripts
├── data/
│   ├── training_dataset_stats.csv      # per-protocol training samples / BGP counts (261,943 total)
│   ├── encoding_training_history.csv   # 50-epoch loss/lr/elapsed for binary/base4/base16
│   ├── encoding_granularity.csv        # unfiltered + filtered/best-cover granularity results
│   ├── icmpv6_top_p_metrics.csv        # Top-p x budget x w/ and w/o correction (24 rows)
│   ├── icmpv6_top_p_run_summary.csv    # archived Top-p run counters/timing (matches metrics.json)
│   ├── multiprotocol_results.csv       # 36 rows: Gungnir/Luori/MAPD across 4 protocols x 3 budgets
│   ├── runtime_stages.csv              # measured B=50 stage timings per protocol
│   ├── noise_sensitivity.csv           # paper values vs exact-DP reproduction
│   ├── fingerprint_patterns.csv        # 88 active port-set patterns over 270,258 BGP prefixes (+ empty row)
│   ├── fingerprint_port_counts.csv     # per-port prefix counts over the same 270,258 prefixes
│   ├── source_manifest.json            # provenance, derivation rules, SHA-256 checksums, audit notes
│   └── paper/
│       ├── table_encoding_granularity.csv
│       ├── table_multiprotocol.csv
│       ├── table_probing_efficiency.csv
│       ├── table_runtime.csv
│       ├── table_pe_comparison.csv
│       ├── table_dataset_comparison.csv
│       ├── table_fingerprint.csv
│       └── table_noise_sensitivity.csv
└── scripts/
    ├── verify_data.py                  # stdlib-only validation & table recomputation
    ├── reproduce_noise_sensitivity.py  # exact DP + optional Monte Carlo replay
    ├── reproduce_fingerprint_table.py  # recompute/verify Table VIII from aggregate CSVs
    ├── plot_icmpv6_budget_correction.py
    ├── plot_multiprotocol_overview.py
    └── plot_encoding_training_loss.py
```

`data/paper/*.csv` are transcriptions of the paper tables used as comparison targets by
`verify_data.py`. The derived source files live directly under `data/`.

## Quick verification

```bash
python3 experiments/scripts/verify_data.py
```

The command exits 0 when all reproducible checks pass and prints warnings for documented paper-vs-artifact
discrepancies. It also checks:

- the bundled model config/training history (`optimized/model/*`);
- the exact 260-token vocabulary rebuilt by `original/data/Population_Gungnir_sample.csv`;
- all 36 multi-protocol rows, all 12 efficiency rows, the encoding table, runtime arithmetic,
  Top-p metrics, the noise table, privacy checks, and manifest SHA-256 checksums.

Reproduce the noise-sensitivity table (and optionally the 50,000-trial Monte Carlo replay):

```bash
python3 experiments/scripts/reproduce_noise_sensitivity.py --monte-carlo-trials 50000
```

Regenerate the figures (requires `matplotlib`, see `experiments/requirements.txt`):

```bash
python3 experiments/scripts/plot_icmpv6_budget_correction.py --output-dir experiments/figures
python3 experiments/scripts/plot_multiprotocol_overview.py --output-dir experiments/figures
python3 experiments/scripts/plot_encoding_training_loss.py --output-dir experiments/figures
```

`plot_multiprotocol_overview.py` writes the four `*_overview_compact.pdf` panels and the shared
legend; the paper's `multiprotocol_overview` figure is composed from these panels.

## Verified settings

### Targets and probing

| Item | Verified value |
|---|---|
| Target BGP routing prefixes | 270,262 (RouteViews IPv6 BGP table) |
| Evaluated protocols | ICMPv6, TCP/80, TCP/443, TCP/22 |
| Budgets per BGP prefix | 10, 30, 50 |
| Budget unit | 16 probe packets (one address from each nibble sub-prefix `0`-`f`) |
| Response threshold | `T = 1.0` (16/16 responsive addresses) |
| Generation attempt limit | 150 per BGP context |
| Max generation length | 9 tokens |
| Sampling temperature | 1.0 |
| Top-p (main runs) | `0.95` for ICMPv6, TCP/80, TCP/443, and TCP/22; sensitivity sweep `0.80/0.85/0.90/0.95` |

### Model and training

| Item | Verified value (artifact) | Paper text |
|---|---|---|
| Architecture | 6 layers, 128 hidden, 8 heads, 2048 FFN, dropout 0.1, post-LN, causal mask | 6-layer decoder, 128, 8 heads |
| Tokenization | base16 nibble (4 bits/token), routing prefix right-padded to nibble boundary | same |
| Positional encoding | RoPE, `rope_base = 10000` | same |
| Vocabulary size | 1,247 (field-specific OOV tokens 19-23) | 1,247 / base-16 suffix vocab 16 |
| Optimizer | Adam, lr `3e-4`, 200-step linear warmup + cosine decay to 0.1x, grad clip 1.0 | same |
| Batch | global 256 x accum 2 = effective **512** per optimizer step, 2-GPU DDP (local 128/GPU) | same (effective 512, global 256 x accum 2, 2-GPU DDP) |
| Training epochs | 50 (25,600 optimizer steps, `sample_weighted_loss=true`) | 50 |
| Hardware | Intel Xeon Platinum 8163 2.50 GHz, 62 GB RAM, 100 Mbps; 2x NVIDIA Tesla V100-SXM2-16GB (training DDP), 1x V100 for inference | same |
| Measured pre-training | **1,211.195 s = 0.336 h** (2-GPU DDP) | 6.8 h (legacy entry; see notes) |
| Final training loss | 1.4542 (epoch 1: 2.5734) | - |
| Inference batch | `generator_batch_size = 1024`, `generation_group_size = 1024` | 1,024 |
| Online fine-tuning | 1 Adam step per 20 newly confirmed samples, lr `1e-5`, grad clip 1.0, min suffix 1 bit; Transformer layers only | matches paper |
| Partial refinement | min hits 1, max depth 4 nibbles, max 2 children/node, 8 units/BGP, 1,024 units global | matches paper |
| Granularity correction | enabled in main runs; 16-address rounds, threshold `T=1.0`, `l_c = floor((l_p-l_bgp)/2)` halved each round, returns shortest probed active `l*` | matches paper |

### Training dataset (base-16)

| Protocol | Samples | Routing prefixes | Max seeds per BGP |
|---|---:|---:|---:|
| ICMPv6 | 102,313 | 2,996 | 1,000 |
| TCP/80 | 71,008 | 1,275 | 1,000 |
| TCP/443 | 53,244 | 1,113 | 1,000 |
| TCP/22 | 35,378 | 343 | 1,000 |
| **Total** | **261,943** | **5,727** | - |

### Filtering and budget truncation

- Filtering removes a result FRP prefix when it equals or is contained in any BGP FRP prefix from the
  merged FRP-watcher `server_routing` window; shortest-covering de-duplication then keeps only the
  shortest (widest) prefix among equal/contained results.
- Filter windows: TCP/80 7 days (2,429 prefixes), TCP/443 7 days (2,494), ICMPv6 7 days plus the
  low-rate verified list (7,246), **TCP/22 only 1 day (2026-12-19, 1,608 prefixes)**.
- For Gungnir, `B=10` and `B=30` rows are retrospective truncations of the `B=50` candidate trace
  (`first_hit_unmatched=0`), not independent online reruns; their probe costs are nominal
  (`selected_candidates * 16` packets), while `B=50` has measured scanner probe packets.
- Cost accounting uses two conventions: actual probe packets and 16-packet budget units
  (`packets / 16`). The efficiency table uses `nominal 16-packet units` = `selected_candidates`
  (Gungnir/Luori) or `units_16` (MAPD); the overview figure uses full probe packets / 16 for Luori,
  which is slightly larger than `selected_candidates` for Luori.

## Table verification status

| Paper item | Status | Notes |
|---|---|---|
| Training dataset statistics | Verified | Matches `Population_Gungnir_base16.csv` exactly |
| Encoding granularity table (427/434/495) | Verified | Filtered + shortest-cover values; unfiltered post-correction values are 558/561/628 routing, 58/57/82 AS, 8.54/8.49/8.54e29 space |
| ICMPv6 Top-p p=0.95 B=50 headline (2,681 / 291 / 1.43e31) | Verified | From `icmpv6_top095_budget_truncation.json` |
| ICMPv6 Top-p run metrics (`metrics.json`) | Verified | Confirmed/generated/attempts/probes/time/update rounds all match |
| Appendix multi-protocol table (36 rows) | Verified | FRPs/routing/AS exact; space rounded to 4 sig figs |
| Probing efficiency table (12 rows) | Verified | Recomputed from B=50 nominal units |
| Runtime stage averages and overlap totals | Verified (stage averages) | Generation 1.695 h, scanning 1.768 h, feedback 0.0587 h, measured total 2.475 h; **6.8 h pre-training entry is legacy / not reproducible from bundled artifacts** |
| Noise sensitivity table | Verified | Exact DP matches published 50k Monte-Carlo values within 0.01-0.28 pp / 0.01 bit |
| PE comparison table & `fig/loss_curves.pdf` | **Unverified legacy** | No source artifacts in workspace; values transcribed only |
| Dataset comparison table (Our FRPlist etc.) | **Unverified legacy** | Ecosystem measurement data external to Gungnir repo |
| Active-type fingerprint table (Table VIII) | Verified (aggregate) | 88 non-empty patterns over 270,258 BGP prefixes: 263,111 empty + 7,147 responsive; top-20 cover 6,908 and the remaining 68 cover 239; raw prefix lists not shipped |
| Ecosystem/measurement tables (geolocation, SSH/HTTP, etc.) | Out of scope | Depend on FRP-watcher raw measurement data; not shipped |

## Known paper-vs-artifact discrepancies

These are recorded in `settings.json` and surfaced by `verify_data.py`. In this revision the paper
was updated to use Top-p = 0.95 for all protocols and to describe the actual training/inference
hyperparameters and hardware; the items below remain open.

1. **Pre-training runtime (not fine-tuning):** Paper Table reports 6.8 h pre-training and derives
   totals 10.3/17.4/24.4 h (w/o pipeline), 9.3/14.3/19.3 h (w/ pipeline), and speedups 18.4x/23.3x.
   The bundled `training_history.jsonl` records 1,211.195 s = 0.336 h for the complete 50-epoch
   pre-training of the base16+RoPE model on 2-GPU DDP (25,600 optimizer steps); online fine-tuning
   is separate (96-304 s per protocol in `summary.json`). The 6.8 h entry already appears in initial
   manuscript commit `236ecb9` and likely reflects an earlier training setup not preserved in the
   current workspace. If 6.8 h is retained as an externally measured legacy value, the paper's
   totals are internally consistent; if replaced while keeping the verified stage averages
   (`1.695 h` generation, `1.768 h` scanning, `0.0587 h` feedback, `2.475 h` overlapped total):
   N=1/3/5 totals become ~3.86/10.90/17.94 h (w/o pipeline) and ~2.81/7.76/12.71 h (w/ pipeline),
   giving N=5 speedups ~25.0x / ~35.4x.
2. **Encoding granularity filter edge case:** Reproducing 495 routing / 63 AS / 4.56e28 requires the
   filter to also drop one base-16 `/47` supernet that contains a snapshot prefix. The generic
   equal-or-contained-only rule retains it (496 routing, 1,557 FRPs, 4.565e28 space). Both results
   are documented; paper table matches the union/overlap-filtered result.
3. **TCP/22 filter window:** Only 1 day (1,608 prefixes) vs 7 days for the other protocols; the
   paper does not mention this asymmetry.
4. **"Up to" ratio scope:** 2.5x routing / 2.1x AS / 104x space are the B=50 ratios. Across all
   budgets the maxima are larger (7.17x routing at B=10 TCP/80, 3.90x AS at B=10 TCP/22, 382.8x
   space at B=10 TCP/22). The MAPD >5e6x claim holds for all budgets (minimum 5.88e6x at B=50
   TCP/443).
5. **Legacy positional-encoding and dataset-comparison results:** No source data/logs exist in the
   current workspace. The paper's `fig/loss_curves.pdf` (no PE / Rotary PE / Sinusoidal PE) is a
   different experiment from the binary/base4/base16 training-loss curve included here.
6. **Runtime table N=5:** Measured online summaries cover four protocols; the N=5 row relies on
   linear extrapolation of the four-protocol per-protocol averages.

## Source derivation (workspace artifacts)

`data/source_manifest.json` records the exact logical source files (relative to the author
workspace) and SHA-256 hashes of the generated files. Summary of derivations:

- `training_dataset_stats.csv` ← `gungnir-base16-padded/data/Population_Gungnir_base16.csv`
- `encoding_training_history.csv` ← `encoding_online/models/{binary,base4}/training_history.jsonl`
  and `gungnir-base16-hexrope/model/training_history.jsonl`
- `encoding_granularity.csv` ← `encoding_experiment/results/online_scan_correction_summary.csv`
  plus filtered/overlap+shortest-cover recomputation against the TCP/80 7-day snapshot
  (2,429 prefixes)
- `icmpv6_top_p_metrics.csv` ← `filtered_results/icmpv6_top0{80,85,90,95}_budget_truncation.json`
  and `*_corr_parent_removed_budget_truncation.json`
- `icmpv6_top_p_run_summary.csv` ← `optimized/results/ICMPv6-top-p-20261224/metrics.json` and the
  Budget-truncation metadata above
- `multiprotocol_results.csv` ← four Gungnir budget-truncation JSONs,
  `figure_aux_data/luori_*_budget_summary.json`, `luori_*_early_stop_summary.json`, and
  `figure_aux_data/mapd_summary_coverage.json`
- `runtime_stages.csv` ← `gungnir-base16-hexrope/online-results/*/summary.json` (four main runs)
- `noise_sensitivity.csv` ← exact dynamic program of Algorithm 1; paper values in
  `data/paper/table_noise_sensitivity.csv`
- `fingerprint_patterns.csv` ← aggregate of the 41-combination scan over 270,258 BGP-announced
  prefixes (ICMPv6 + Nmap Top-20 TCP + Nmap Top-20 UDP, confirmed-FRP sets unioned with the
  FRP-watcher `server_routing` 2026-12-29 snapshot), counted by active port-set and annotated
  with the top-2 organizations per pattern; per-port sums in `fingerprint_port_counts.csv`;
  `data/paper/table_fingerprint.csv` transcribes the paper's top-20 table (empty + top-20 +
  Other rows)

If you have authorized raw seed/BGP data and ZMapv6 access, use the repository's `original/` or
`optimized/` pipelines to rerun the end-to-end measurements; this directory focuses on making the
reported aggregate results and settings auditable and independently reproducible.
