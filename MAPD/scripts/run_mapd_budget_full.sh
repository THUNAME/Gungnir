#!/bin/bash
# Run the budgeted MAPD baseline sequentially for the five protocol/port combos.
# Each BGP prefix samples an ordered pool of MAX_BUDGET /64 candidates; budget b
# keeps the first b. Every sampled /64 candidate is probed with 16 addresses
# (one per 0-f subprefix) and counted as FRP only when all 16 respond.
# Usage (from a terminal with cached sudo credentials):
#   sudo -v && bash MAPD/scripts/run_mapd_budget_full.sh
set -euo pipefail

MAPD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$MAPD_DIR/.." && pwd)

INPUT=${INPUT:-$REPO_DIR/data/target_bgp_prefixes.txt}
OUT=${OUT:-$MAPD_DIR/results}
STATE=${STATE:-$MAPD_DIR/work/budget64}
ZMAP=${GUNGNIR_ZMAP_PATH:-/usr/local/sbin/zmap}
UDP53_ZMAP="$MAPD_DIR/scripts/zmap_udp53_compat.sh"
IFACE=${GUNGNIR_INTERFACE:-eno1}
LOCAL_IPV6=${GUNGNIR_LOCAL_IPV6:-2402:f000:6:1401:46a8:42ff:fe43:6d00}
BUDGETS=${BUDGETS:-10,30,50}
MAX_BUDGET=${MAX_BUDGET:-50}
PARENTS_PER_BATCH=${PARENTS_PER_BATCH:-5000}
RATE_PPS=${RATE_PPS:-5000}
SEED=${SEED:-42}

run_one() {
  local name="$1"
  local zmap_path="$2"
  shift 2
  echo "[$(date -Is)] start $name"
  python3 "$MAPD_DIR/scripts/run_mapd_budget64.py" \
    --prefixes "$INPUT" \
    --name "$name" \
    --budgets "$BUDGETS" --max-budget "$MAX_BUDGET" \
    --parents-per-batch "$PARENTS_PER_BATCH" \
    --rate-pps "$RATE_PPS" --seed "$SEED" \
    --interface "$IFACE" --local-ipv6 "$LOCAL_IPV6" \
    --zmap-path "$zmap_path" \
    --state-dir "$STATE" --output-dir "$OUT" \
    "$@"
  echo "[$(date -Is)] done $name"
}

cd "$REPO_DIR"
run_one icmpv6 "$ZMAP" --protocol icmp --port 0
run_one tcp80 "$ZMAP" --protocol tcp --port 80
run_one tcp22 "$ZMAP" --protocol tcp --port 22
run_one tcp443 "$ZMAP" --protocol tcp --port 443
run_one udp53 "$UDP53_ZMAP" --protocol udp --port 53 --dns-domain example.com
echo "[$(date -Is)] all done"
