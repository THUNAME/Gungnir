# MAPD Baseline

Implementation of the budgeted Multi-Level Aliased Prefix Detection (MAPD) baseline from Gasser et al., *"Clusters in the Expanse: Understanding and Unbiasing IPv6 Hitlists"*, ACM IMC 2018, Section 5.1, for per-BGP-prefix probing budgets.

## Logic

Given a list of BGP routing prefixes and a per-prefix budget `B`:

1. Under each BGP routing prefix, sample `B` random `/64` subprefix candidates. The candidates are drawn from an ordered, deterministic pool of `MAX_BUDGET` (default 50) unique `/64` children per prefix; budget `b` keeps the first `b` candidates, so budget 10 ⊂ budget 30 ⊂ budget 50. Prefixes longer than `/64` have no `/64` child and are skipped; a `/64` prefix has itself as its single candidate.
2. For each sampled `/64` candidate, independently probe 16 addresses, one in each of its 16 4-bit subprefixes `[0-f]` (one random address per subprefix).
3. Mark the sampled `/64` candidate as aliased (fully responsive, FRP) only when all 16 probes respond (`response_threshold=1.0`, 16/16).
4. The result for budget `b` is the deduplicated set of aliased `/64` prefixes among the first `b` sampled candidates of each BGP prefix. Probing the first `max(budgets)` candidates once yields the hit sets for all requested nested budgets without duplicate probing.

All sampled candidates use the same per-prefix deterministic RNG (`blake2b(seed|prefix)`, `--seed 42`), and probe addresses use `blake2b(seed|candidate|probe)`, so the sampling order and probe addresses are identical across protocols.

## Contents

```
MAPD/
├── mapd.py                       # Candidate-prefix 16/16 probing helpers (ZMapProbeBackend, nibble sampling)
├── zmapv6_runtime.py             # ZMapv6 wrapper copy required by mapd.py
├── scripts/
│   ├── run_mapd_budget64.py      # Budgeted MAPD baseline implementation (resumable batched probing)
│   ├── run_mapd_budget_full.sh   # Five-protocol sequential driver
│   └── zmap_udp53_compat.sh      # Adapts `--probe-args name:<domain>` to `A,<domain>` for the local zmap
└── results/
    ├── budget10/mapd_<protocol>_aliased.txt   # aliased /64 prefixes for budget 10
    ├── budget30/mapd_<protocol>_aliased.txt   # aliased /64 prefixes for budget 30
    ├── budget50/mapd_<protocol>_aliased.txt   # aliased /64 prefixes for budget 50
    └── budget_sampling_summary.json           # parameters, counts, output paths per protocol
```

## Usage

Run all five protocol/port combinations sequentially from a terminal with cached sudo credentials:

```bash
sudo -v
RATE_PPS=60000 bash MAPD/scripts/run_mapd_budget_full.sh
```

Environment variables: `BUDGETS` (default `10,30,50`), `MAX_BUDGET` (default `50`, the master `/64` candidate pool size), `PARENTS_PER_BATCH` (default `5000`), `RATE_PPS` (default `5000`, ZMap packets/s), `SEED` (default `42`), `GUNGNIR_ZMAP_PATH` (default `/usr/local/sbin/zmap`), `GUNGNIR_INTERFACE` (`eno1`), `GUNGNIR_LOCAL_IPV6`, `OUT`, and `STATE`.

Probing progress is checkpointed per batch under `MAPD/work/budget64/<protocol>/`; rerunning the same command resumes unfinished batches. Single-combo invocation:

```bash
python3 MAPD/scripts/run_mapd_budget64.py \
    --prefixes data/target_bgp_prefixes.txt \
    --name icmpv6 --protocol icmp --port 0 \
    --budgets 10,30,50 --max-budget 50 --parents-per-batch 5000 \
    --rate-pps 60000 --seed 42 \
    --interface eno1 --local-ipv6 '<your-source-ipv6>' \
    --zmap-path /usr/local/sbin/zmap
```

For UDP/53, pass `--zmap-path MAPD/scripts/zmap_udp53_compat.sh` because the local `/usr/local/sbin/zmap` `ipv6_dns` module expects `--probe-args A,<domain>` while `zmapv6_runtime.py` passes `name:<domain>`.

## Workload

On the 270,262-prefix `data/target_bgp_prefixes.txt` list, probing the first 50 candidates per prefix yields nested budget 10, 30, and 50 results in one scan:

- Budget 10: 2,700,528 sampled `/64` candidates (subset of budget 30/50).
- Budget 30: 8,101,128 sampled `/64` candidates (subset of budget 50).
- Budget 50: 13,501,728 sampled `/64` candidates × 16 probes = 216,027,648 probes per protocol/port combo.
- Five combos share no probes: ~1.08B probes total. At `RATE_PPS=60000` the pure sending time is ~60 min per combo (~5 h total) plus address generation/batch-cooldown overhead (typically ~8-10 h total); at `RATE_PPS=5000` it is ~12 h per combo (~65-70 h total).

Each batch uses one ZMap invocation with 16 addresses per unique sampled `/64` candidate. Results are only written after all batches for a combo finish (and are re-aggregated on rerun).
