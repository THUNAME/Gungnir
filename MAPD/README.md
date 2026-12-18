# MAPD Baseline

Implementation and full-run results of the canonical Multi-Level Aliased Prefix Detection (MAPD) baseline from Gasser et al., *"Clusters in the Expanse: Understanding and Unbiasing IPv6 Hitlists"*, ACM IMC 2018, Section 5.1.

For each candidate prefix, MAPD draws one pseudo-random address from each of the 16 4-bit subprefixes `[0-f]` and labels the prefix as aliased (fully responsive) only when all 16 probes receive responses. Prefixes with fewer than 16 addresses are enumerated completely.

## Contents

```
MAPD/
├── mapd.py                      # MAPD implementation (prefix and hitlist modes)
├── zmapv6_runtime.py            # ZMapv6 wrapper copy required by mapd.py
├── scripts/
│   ├── run_mapd_full.sh         # Sequential full-run driver for the five protocol/port combos
│   ├── sample_budget_prefixes.py# Nested 50→30/10 /64 candidate sampling from previous hits
│   └── zmap_udp53_compat.sh     # Adapts `--probe-args name:<domain>` to `A,<domain>` for the local zmap
└── results/
    ├── mapd_{icmpv6,tcp80,tcp22,tcp443,udp53}_aliased.txt
    ├── mapd_{icmpv6,tcp80,tcp22,tcp443,udp53}.json.xz
    ├── budget{10,30}/mapd_<protocol>_aliased.txt
    ├── budget_sampling_summary.json
    └── summary.json
```

## Usage

`--mode prefix` treats each input prefix as a candidate; `--mode hitlist` maps input IPv6 addresses to all containing `/64`, `/68`, ..., `/124` prefixes in 4-bit steps and applies `--min-targets` (with `/64` exempt).

```bash
python3 MAPD/mapd.py data/target_bgp_prefixes.txt \
    --mode prefix --protocol icmp \
    --interface eno1 --local-ipv6 '<your-source-ipv6>' \
    --zmap-path /usr/local/sbin/zmap \
    --batch-size 50000 --rate-pps 5000 --seed 42 \
    --output-json mapd_icmpv6.json \
    --aliased-output mapd_icmpv6_aliased.txt
```

`--zmap-path` defaults to `../.local-tools/zmapv6/build/src/zmap`; pass the actual ZMapv6 binary path (or set `GUNGNIR_ZMAP_PATH`) when ZMapv6 is installed elsewhere. Probing uses ZMapv6 modules `icmp6_echoscan`, `ipv6_tcp_synscan`, and `ipv6_dns` (UDP/53) and invokes ZMap through `sudo -n` by default; configure non-interactive or cached sudo credentials in advance.

For UDP/53, `zmapv6_runtime.py` passes `--probe-args name:<domain>` to `ipv6_dns`, while some ZMap builds (including `/usr/local/sbin/zmap`) expect `--probe-args A,<domain>`. `scripts/zmap_udp53_compat.sh` performs this argument translation; pass it via `--zmap-path` for UDP/53 runs without modifying the repository code.

Full five-protocol run:

```bash
sudo -v
bash MAPD/scripts/run_mapd_full.sh
```

The script reads `data/target_bgp_prefixes.txt` and writes uncompressed `mapd_<name>.json` and `mapd_<name>_aliased.txt` under `MAPD/results/` (override paths via `INPUT`, `OUT`, `GUNGNIR_ZMAP_PATH`, `GUNGNIR_INTERFACE`, `GUNGNIR_LOCAL_IPV6`, `BATCH_SIZE`, `RATE_PPS`, and `SEED`).

## Full-run results (2026-12-17)

Configuration: `--mode prefix --response-threshold 1.0 --batch-size 50000 --rate-pps 5000 --seed 42` on `data/target_bgp_prefixes.txt` (270,262 BGP prefixes, 4,324,133 probes per protocol, i.e. 270,258.3125 sixteen-probe budget units). All five runs used the same seed, so each candidate prefix was probed with the same 16 addresses across protocols. Total wall time was 81.5 minutes for the five sequential runs (~16.3 minutes each, including ZMap's 8 s cooldown per batch).

| Protocol | Port | Probes | Aliased prefixes (16/16) | Elapsed |
|---|---:|---:|---:|---:|
| ICMPv6 | — | 4,324,133 | 5,350 | 16m19s |
| TCP/80 | 80 | 4,324,133 | 2,213 | 16m18s |
| TCP/22 | 22 | 4,324,133 | 1,308 | 16m18s |
| TCP/443 | 443 | 4,324,133 | 2,287 | 16m17s |
| UDP/53 | 53 | 4,324,133 | 75 | 16m17s |

Overlaps: union of the five aliased sets = 6,093; intersection of all five = 4; pairwise ICMPv6∩TCP443 = 1,833, ICMPv6∩TCP80 = 1,865, TCP80∩TCP443 = 2,135, ICMPv6∩TCP22 = 921 (full matrix in `results/summary.json`).

Result files:

- `results/mapd_<name>_aliased.txt`: discovered aliased prefixes, one per line.
- `results/mapd_<name>.json.xz`: full per-candidate output (270,262 records with `prefix`, `level`, `probes`, `responsive`, `required_responses`, `is_aliased`), xz-compressed; decompress with `xz -dc results/mapd_icmpv6.json.xz > mapd_icmpv6.json` (~53 MB uncompressed each).
- `results/summary.json`: run metadata, per-protocol counts, aliased-prefix breakdown by prefix length, cross-protocol overlaps, and SHA-256 checksums.

## Budget-nested /64 candidate sampling (budgets 10 and 30)

`MAPD/scripts/sample_budget_prefixes.py` samples /64 candidate prefixes under each of the 270,262 BGP prefixes with a shared 50-sample master pool: every prefix draws an ordered pseudo-random list of 50 unique /64 children (per-prefix `blake2b(seed|prefix)` RNG, `--seed 42`; the order is identical across protocols). Budget `b` uses the first `b` draws per prefix, so budget 10 ⊂ budget 30 ⊂ budget 50; prefixes longer than `/64` (4 prefixes) have no `/64` child and are skipped. Reusing the previous MAPD aliased prefixes as the hit set (`mapd_<protocol>_aliased.txt`), a sampled `/64` counts as a hit when it is contained in any aliased prefix of that protocol. No additional probing was performed for these budget slices.

| Protocol | Budget 10 hit `/64` | Budget 10 hit target prefixes | Budget 30 hit `/64` | Budget 30 hit target prefixes |
|---|---:|---:|---:|---:|
| ICMPv6 | 54,181 | 5,454 | 162,554 | 5,464 |
| TCP/80 | 22,198 | 2,229 | 66,601 | 2,234 |
| TCP/22 | 13,299 | 1,345 | 39,886 | 1,348 |
| TCP/443 | 22,934 | 2,304 | 68,815 | 2,308 |
| UDP/53 | 758 | 79 | 2,276 | 79 |

Total candidates drawn per protocol: 2,700,528 at budget 10 and 8,101,128 at budget 30. Hit target prefixes slightly exceed the previous aliased counts because the BGP list contains overlapping (nested) prefixes, so some more-specific target prefixes also sample inside an aliased region. Outputs are in `results/budget10/` and `results/budget30/` (`mapd_<protocol>_aliased.txt`, one `/64` prefix per line); per-protocol counts and parameters are in `results/budget_sampling_summary.json`. Reproduce with `python3 MAPD/scripts/sample_budget_prefixes.py` from the repository root.
