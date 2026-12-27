#!/usr/bin/env bash
# Portable weekly-pipeline orchestration for the original (ICNP 2025) Gungnir.
# Stages: prepare_targets -> generate -> trap_det/trap.py -> select_shortest_prefixes.
# All paths default to this directory and can be overridden via environment variables.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python3}
RESULT_ROOT=${RESULT_ROOT:-$ROOT/results}
FRP_ROOT=${FRP_ROOT:-$ROOT/published}
UPLOAD_SCRIPT=${UPLOAD_SCRIPT:-}
LOCAL_IPV6=${LOCAL_IPV6:-}
INTERFACE=${INTERFACE:-eth0}
DNS_DOMAIN=${DNS_DOMAIN:-example.com}
SCAN_RATE=${SCAN_RATE:-0}
BGP_RATE=${BGP_RATE:-10}
AS_RATE=${AS_RATE:-0}
BATCH_TARGETS=${BATCH_TARGETS:-0}
RESPONSE_THRESHOLD=${RESPONSE_THRESHOLD:-0.75}
TIMEOUT_MODEL=${TIMEOUT_MODEL:-10800}
TIMEOUT_TRAP=${TIMEOUT_TRAP:-86400}
SKIP_GENERATION=${SKIP_GENERATION:-0}
UPLOAD_RESULTS=${UPLOAD_RESULTS:-0}
if [ -n "${ZMAP_PATH:-}" ] && [ -z "${GUNGNIR_ZMAP_PATH:-}" ]; then
    export GUNGNIR_ZMAP_PATH="$ZMAP_PATH"
fi
TASK_DATE=${RESULT_DATE:-$(date +%F)}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
WORK_DIR="$RESULT_ROOT/$RUN_ID"
LOG_FILE="$WORK_DIR/run.log"
read -r -a PROTOS <<< "${PROTOCOLS:-ICMPv6}"
declare -A SOURCES

mkdir -p "$WORK_DIR" "$RESULT_ROOT" "$FRP_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1
LOCK_DIR=${LOCK_DIR:-/tmp/gungnir-locks}
mkdir -p "$LOCK_DIR"
exec 9>"$LOCK_DIR/gungnir_run_week.lock"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] another run_week.sh is still running; skip"
    exit 0
fi

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "ERROR: $*"; exit 1; }

run_required() {
    local stage=$1 timeout_seconds=$2
    shift 2
    log "START $stage: $*"
    if [ "$timeout_seconds" = 0 ]; then
        "$@"
    else
        timeout --signal=TERM --kill-after=60 "$timeout_seconds" "$@"
    fi
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        fail "stage=$stage rc=$rc; no partial result will be published"
    fi
    log "DONE $stage"
}

protocol_config() {
    case "$1" in
        ICMPv6) SCAN_PROTOCOL=icmp; SCAN_PORT=0 ;;
        TCP22) SCAN_PROTOCOL=tcp; SCAN_PORT=22 ;;
        TCP80) SCAN_PROTOCOL=tcp; SCAN_PORT=80 ;;
        TCP443) SCAN_PROTOCOL=tcp; SCAN_PORT=443 ;;
        UDP53) SCAN_PROTOCOL=udp; SCAN_PORT=53 ;;
        *) fail "unknown protocol $1" ;;
    esac
}

publish_file() {
    local source=$1 destination=$2 temporary
    mkdir -p "$(dirname "$destination")"
    temporary=$(mktemp "$(dirname "$destination")/.$(basename "$destination").tmp.XXXXXX")
    if ! cp "$source" "$temporary" || ! chmod 0644 "$temporary" || ! mv "$temporary" "$destination"; then
        rm -f "$temporary"
        fail "cannot atomically publish $destination"
    fi
}

[ -x "$PYTHON" ] || fail "Python is not executable: $PYTHON"
[ -f "$ROOT/data/latestv6.dat" ] || fail "missing BGP database: $ROOT/data/latestv6.dat"
cd "$ROOT" || fail "cannot enter $ROOT"
log "BEGIN run_id=$RUN_ID date=$TASK_DATE threshold=$RESPONSE_THRESHOLD protocols=${PROTOS[*]}"

if [ "$SKIP_GENERATION" != 1 ]; then
    for proto in "${PROTOS[@]}"; do
        run_required "prepare_targets $proto" "$TIMEOUT_MODEL" \
            "$PYTHON" "$ROOT/prepare_targets.py" --target-type "$proto" \
            --routing-prefix-file "$ROOT/data/routingprefix.txt" \
            --target-csv "$ROOT/Prediction/Target_$proto.csv"
        : > "$ROOT/Prediction/generated_$proto.txt"
        run_required "generate $proto" "$TIMEOUT_MODEL" \
            "$PYTHON" "$ROOT/generate.py" --target-type "$proto" \
            --seed-file "$ROOT/data/FRPseed/$proto.txt" \
            --target-csv "$ROOT/Prediction/Target_$proto.csv" \
            --output-file "$ROOT/Prediction/generated_$proto.txt"
    done
fi

[ -n "$LOCAL_IPV6" ] || fail "请设置 LOCAL_IPV6 为本机可用的 IPv6 源地址（扫描阶段必需）"

# Freeze all inputs before scanning.
for proto in "${PROTOS[@]}"; do
    SOURCES[$proto]="$ROOT/Prediction/generated_$proto.txt"
    [ -s "${SOURCES[$proto]}" ] || fail "missing or empty $proto input: ${SOURCES[$proto]}"
    log "INPUT $proto ${SOURCES[$proto]} sha256=$(sha256sum "${SOURCES[$proto]}" | awk '{print $1}')"
done

for proto in "${PROTOS[@]}"; do
    protocol_config "$proto"
    run_dir="$WORK_DIR/$proto"
    generated_dir="$run_dir/generated"
    zmap_dir="$run_dir/zmap"
    mkdir -p "$generated_dir" "$zmap_dir"
    source_file=${SOURCES[$proto]}
    trap_input="$run_dir/trap-input.txt"
    cp "$source_file" "$trap_input" || fail "cannot snapshot $proto input"

    trap_file="$run_dir/trap-full.txt"
    : > "$trap_file" || fail "cannot initialize $proto trap output"
    run_required "trap $proto" "$TIMEOUT_TRAP" \
        "$PYTHON" "$ROOT/trap_det/trap.py" \
        --predict_path "$trap_input" --bgp-dat "$ROOT/data/latestv6.dat" \
        --local_ipv6 "$LOCAL_IPV6" --generated_folder "$generated_dir" \
        --zmap_folder "$zmap_dir" --outputfrp "$trap_file" \
        --protocol "$SCAN_PROTOCOL" --port "$SCAN_PORT" --dns-domain "$DNS_DOMAIN" \
        --interface "$INTERFACE" \
        --response-threshold "$RESPONSE_THRESHOLD" --batch-rate "$SCAN_RATE" \
        --bgp-rate "$BGP_RATE" --as-rate "$AS_RATE" --batch-targets "$BATCH_TARGETS"

    run_required "shortest output $proto" 3600 \
        "$PYTHON" "$ROOT/tools/select_shortest_prefixes.py" \
        --input "$trap_file" --output "$run_dir/final.txt"
    log "COUNTS $proto input=$(wc -l < "$trap_input") trap=$(wc -l < "$trap_file") final=$(wc -l < "$run_dir/final.txt")"
done

for proto in "${PROTOS[@]}"; do
    publish_file "$WORK_DIR/$proto/final.txt" "$FRP_ROOT/$proto/$TASK_DATE-$proto.txt"
    log "PUBLISHED $proto $FRP_ROOT/$proto/$TASK_DATE-$proto.txt"
done

if [ "$UPLOAD_RESULTS" = 1 ]; then
    [ -n "$UPLOAD_SCRIPT" ] || fail "UPLOAD_RESULTS=1 需要设置 UPLOAD_SCRIPT"
    [ -x "$UPLOAD_SCRIPT" ] || fail "upload script is not executable: $UPLOAD_SCRIPT"
    run_required "upload results" 900 bash "$UPLOAD_SCRIPT"
fi

log "COMPLETE run_id=$RUN_ID work_dir=$WORK_DIR uploaded=$UPLOAD_RESULTS"
