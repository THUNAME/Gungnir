#!/bin/bash
# Run the five-protocol MAPD baseline sequentially on the repository BGP prefix list.
# Usage (from a terminal with cached sudo credentials):
#   sudo -v && bash MAPD/scripts/run_mapd_full.sh
# Outputs are written to MAPD/results as mapd_<name>.json and mapd_<name>_aliased.txt.
set -euo pipefail

MAPD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$MAPD_DIR/.." && pwd)

INPUT=${INPUT:-$REPO_DIR/data/target_bgp_prefixes.txt}
OUT=${OUT:-$MAPD_DIR/results}
ZMAP=${GUNGNIR_ZMAP_PATH:-/usr/local/sbin/zmap}
UDP53_ZMAP="$MAPD_DIR/scripts/zmap_udp53_compat.sh"
IFACE=${GUNGNIR_INTERFACE:-eno1}
LOCAL_IPV6=${GUNGNIR_LOCAL_IPV6:-2402:f000:6:1401:46a8:42ff:fe43:6d00}
BATCH_SIZE=${BATCH_SIZE:-50000}
RATE_PPS=${RATE_PPS:-5000}
SEED=${SEED:-42}

mkdir -p "$OUT"

run_one() {
  local name="$1"; shift
  local zmap_path="$1"; shift
  local json="$OUT/mapd_${name}.json"
  local aliased="$OUT/mapd_${name}_aliased.txt"
  if [ -s "$json" ]; then
    echo "[$(date -Is)] skip $name (existing $json)"
    return 0
  fi
  echo "[$(date -Is)] start $name"
  python3 "$MAPD_DIR/mapd.py" "$INPUT" \
    --mode prefix \
    --interface "$IFACE" --local-ipv6 "$LOCAL_IPV6" \
    --zmap-path "$zmap_path" \
    --batch-size "$BATCH_SIZE" --rate-pps "$RATE_PPS" --seed "$SEED" \
    --output-json "$json" --aliased-output "$aliased" \
    "$@"
  echo "[$(date -Is)] done $name"
}

cd "$REPO_DIR"
run_one icmpv6 "$ZMAP" --protocol icmp
run_one tcp80  "$ZMAP" --protocol tcp --port 80
run_one tcp22  "$ZMAP" --protocol tcp --port 22
run_one tcp443 "$ZMAP" --protocol tcp --port 443
run_one udp53  "$UDP53_ZMAP" --protocol udp --port 53 --dns-domain example.com
echo "[$(date -Is)] all done"
