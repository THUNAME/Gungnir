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
│   └── zmap_udp53_compat.sh     # Adapts `--probe-args name:<domain>` to `A,<domain>` for the local zmap
└── results/
    ├── mapd_{icmpv6,tcp80,tcp22,tcp443,udp53}_aliased.txt
    ├── mapd_{icmpv6,tcp80,tcp22,tcp443,udp53}.json.xz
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
