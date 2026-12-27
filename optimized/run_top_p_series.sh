#!/usr/bin/env bash
# 顺序运行多组 Top-p 在线实验（默认：ICMPv6，Top-p = 0.80 / 0.85 / 0.90 / 0.95）。
# 每组固定 B=50、A=150、T=1.0、online fine-tune、partial refine，并单独输出目录与日志。
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON=${PYTHON:-python}
PROTOCOL=${PROTOCOL:-ICMPv6}
TOP_P_VALUES=${TOP_P_VALUES:-"0.80 0.85 0.90 0.95"}
DEVICE=${DEVICE:-cuda:0}
MODEL_PATH=${MODEL_PATH:-$SCRIPT_DIR/model/Gungnir.pth}
DATASET=${DATASET:-}
INPUT=${INPUT:-$SCRIPT_DIR/data/Target_${PROTOCOL}_latest.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-$SCRIPT_DIR/online-results/$PROTOCOL}
LOG_ROOT=${LOG_ROOT:-$SCRIPT_DIR/logs/$PROTOCOL}
LOCAL_IPV6=${LOCAL_IPV6:-}
INTERFACE=${INTERFACE:-eth0}
ZMAP_PATH=${ZMAP_PATH:-${GUNGNIR_ZMAP_PATH:-}}
GRANULARITY_CORRECTION=${GRANULARITY_CORRECTION:-1}
CORRECTION_TAG=""
if [[ "$GRANULARITY_CORRECTION" == "0" || "$GRANULARITY_CORRECTION" == "false" || "$GRANULARITY_CORRECTION" == "no" ]]; then
    CORRECTION_TAG="-nocorr"
fi
RUN_PREFIX=${RUN_PREFIX:-online-base16-hexrope${CORRECTION_TAG}}
RUN_TIMEOUT_SECONDS=${RUN_TIMEOUT_SECONDS:-86400}
GATE_LIMIT=${GATE_LIMIT:-32}
GATE_SAMPLES=${GATE_SAMPLES:-16}

fail() { echo "ERROR: $*" >&2; exit 1; }

if [[ "$PYTHON" == */* ]]; then
    [[ -x "$PYTHON" ]] || fail "Python 不可执行: $PYTHON"
else
    command -v "$PYTHON" >/dev/null 2>&1 || fail "Python 不可执行: $PYTHON"
fi
[[ -s "$MODEL_PATH" ]] || fail "模型权重不存在: $MODEL_PATH"
[[ -s "$INPUT" ]] || fail "目标输入不存在: $INPUT"
[[ -d "$SCRIPT_DIR/Gungnir" ]] || fail "缺少运行时目录: $SCRIPT_DIR/Gungnir"
[[ -s "$SCRIPT_DIR/Gungnir/data/latestv6.dat" ]] || fail "缺少 pyasn 数据库: $SCRIPT_DIR/Gungnir/data/latestv6.dat"
[[ -f "$SCRIPT_DIR/run_base16_online_pipeline.sh" ]] || fail "缺少 run_base16_online_pipeline.sh"
[[ -n "$LOCAL_IPV6" ]] || fail "请设置 LOCAL_IPV6 为本机可用的 IPv6 源地址"
if [[ -z "$ZMAP_PATH" ]]; then
    ZMAP_PATH=$(command -v zmap || true)
fi
[[ -n "$ZMAP_PATH" && -x "$ZMAP_PATH" ]] || fail "找不到可执行 ZMap，请设置 ZMAP_PATH"
ip -6 addr show dev "$INTERFACE" | grep -F "inet6 $LOCAL_IPV6/" >/dev/null \
    || fail "$INTERFACE 上未配置 $LOCAL_IPV6"
sudo -n true || fail "sudo -n 不可用"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"

run_one() {
    local top_p="$1"
    local tag run_id work_dir gate_json gate_log run_log started elapsed rc
    tag=$(awk -v p="$top_p" 'BEGIN { printf "top%03d", p * 100 + 0.5 }')
    run_id="${RUN_PREFIX}-${tag}-partial-refine-b50-feedback"
    work_dir="$OUTPUT_ROOT/$run_id"
    gate_json="$LOG_ROOT/gate_${PROTOCOL}_${tag}${CORRECTION_TAG}.json"
    gate_log="$LOG_ROOT/gate_${PROTOCOL}_${tag}${CORRECTION_TAG}.log"
    run_log="$LOG_ROOT/run_${PROTOCOL}_${tag}${CORRECTION_TAG}.log"

    if [[ -e "$work_dir" ]]; then
        if [[ -s "$work_dir/summary.json" ]] && "$PYTHON" - "$work_dir/summary.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    summary = json.load(handle)
if not summary.get("complete"):
    raise SystemExit(1)
PY
        then
            echo "[$(date -Is)] SKIP_COMPLETE top_p=$top_p run_id=$run_id summary=$work_dir/summary.json"
            return 0
        fi
        fail "输出目录已存在但不是完整结果，请手动检查/移走: $work_dir"
    fi

    echo "[$(date -Is)] GATE_START protocol=$PROTOCOL top_p=$top_p run_id=$run_id"
    if ! "$PYTHON" "$SCRIPT_DIR/base16_gate.py" \
        --model "$MODEL_PATH" \
        --input "$INPUT" \
        --output "$gate_json" \
        --limit "$GATE_LIMIT" \
        --samples "$GATE_SAMPLES" \
        --top-p "$top_p" \
        --device "$DEVICE" >"$gate_log" 2>&1; then
        cat "$gate_log" >&2 || true
        fail "gate 未通过 protocol=$PROTOCOL top_p=$top_p"
    fi
    echo "[$(date -Is)] GATE_PASSED protocol=$PROTOCOL top_p=$top_p $(tr '\n' ' ' < "$gate_json")"

    echo "[$(date -Is)] RUN_START protocol=$PROTOCOL top_p=$top_p granularity_correction=$GRANULARITY_CORRECTION run_id=$run_id device=$DEVICE input=$INPUT"
    started=$(date +%s)
    set +e
    PYTHON="$PYTHON" \
    TOP_P="$top_p" \
    RUN_ID="$run_id" \
    INPUT="$INPUT" \
    OUTPUT_ROOT="$OUTPUT_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    DATASET="$DATASET" \
    DEVICE="$DEVICE" \
    LOCAL_IPV6="$LOCAL_IPV6" \
    INTERFACE="$INTERFACE" \
    ZMAP_PATH="$ZMAP_PATH" \
    GRANULARITY_CORRECTION="$GRANULARITY_CORRECTION" \
    timeout --signal=TERM --kill-after=60 "$RUN_TIMEOUT_SECONDS" \
        bash "$SCRIPT_DIR/run_base16_online_pipeline.sh" >>"$run_log" 2>&1
    rc=$?
    set -e
    elapsed=$(( $(date +%s) - started ))
    echo "[$(date -Is)] RUN_END protocol=$PROTOCOL top_p=$top_p rc=$rc elapsed_seconds=$elapsed"

    if [[ "$rc" -ne 0 || ! -s "$work_dir/summary.json" ]]; then
        fail "运行未完成或未生成 summary.json：rc=$rc work_dir=$work_dir log=$run_log"
    fi
    "$PYTHON" - "$work_dir/summary.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    summary = json.load(handle)
if not summary.get("complete"):
    raise SystemExit("summary.complete != true")
print("HEXROPE_SUMMARY_OK", sys.argv[1])
PY
    echo "[$(date -Is)] RUN_COMPLETE protocol=$PROTOCOL top_p=$top_p summary=$work_dir/summary.json"
}

for top_p in $TOP_P_VALUES; do
    awk -v p="$top_p" 'BEGIN { exit !(p ~ /^[0-9]+(\.[0-9]+)?$/ && p + 0 > 0 && p + 0 <= 1) }' \
        || fail "非法 TOP_P 值: $top_p"
    run_one "$top_p"
done

echo "[$(date -Is)] ALL_RUNS_COMPLETE protocol=$PROTOCOL top_p_values=$TOP_P_VALUES output_root=$OUTPUT_ROOT"
