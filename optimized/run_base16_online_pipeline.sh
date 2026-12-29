#!/usr/bin/env bash
# 正式 base16（4-bit nibble）+ /64 目标长度 + 反馈/在线微调流水线。
# 所有路径默认相对本仓库；可通过环境变量覆盖。
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=${PYTHON:-python}
PIPELINE=${PIPELINE:-$SCRIPT_DIR/base16_online_pipeline.py}
GUNGNIR_ROOT=${GUNGNIR_ROOT:-$SCRIPT_DIR/Gungnir}
INPUT=${INPUT:-$SCRIPT_DIR/data/Target_ICMPv6_latest.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-$SCRIPT_DIR/online-results}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
WORK_DIR="$OUTPUT_ROOT/$RUN_ID"
LOCAL_IPV6=${LOCAL_IPV6:-}
INTERFACE=${INTERFACE:-eth0}
ZMAP_WORKERS=${ZMAP_WORKERS:-2}
MIXED_SCAN=${MIXED_SCAN:---mixed-scan}
DECODE_DEDUP=${DECODE_DEDUP:---no-decode-dedup}
ONLINE_FINETUNE=${ONLINE_FINETUNE:---online-finetune}
ONLINE_BATCH_SIZE=${ONLINE_BATCH_SIZE:-20}
ONLINE_LEARNING_RATE=${ONLINE_LEARNING_RATE:-1e-5}
ONLINE_STEPS=${ONLINE_STEPS:-1}
ONLINE_GRADIENT_CLIP=${ONLINE_GRADIENT_CLIP:-1.0}
ONLINE_FLUSH_PARTIAL=${ONLINE_FLUSH_PARTIAL:---online-flush-partial}
ONLINE_CHECKPOINTS=${ONLINE_CHECKPOINTS:---no-online-checkpoints}
ONLINE_MIN_SUFFIX_BITS=${ONLINE_MIN_SUFFIX_BITS:-1}
KV_CACHE=${KV_CACHE:-1}
KV_CACHE_FLAG=--no-kv-cache
if [[ "$KV_CACHE" == "1" || "$KV_CACHE" == "true" || "$KV_CACHE" == "yes" ]]; then KV_CACHE_FLAG=--kv-cache; fi
SCAN_MAX_WAIT=${SCAN_MAX_WAIT:-20.0}
RESPONSE_THRESHOLD=${RESPONSE_THRESHOLD:-1.0}
PARTIAL_REFINE=${PARTIAL_REFINE:-1}
PARTIAL_REFINE_FLAG=--partial-refine
if [[ "$PARTIAL_REFINE" == "0" || "$PARTIAL_REFINE" == "false" || "$PARTIAL_REFINE" == "no" ]]; then PARTIAL_REFINE_FLAG=--no-partial-refine; fi
PARTIAL_REFINE_MIN_HITS=${PARTIAL_REFINE_MIN_HITS:-1}
PARTIAL_REFINE_MAX_DEPTH=${PARTIAL_REFINE_MAX_DEPTH:-4}
PARTIAL_REFINE_MAX_CHILDREN_PER_NODE=${PARTIAL_REFINE_MAX_CHILDREN_PER_NODE:-2}
PARTIAL_REFINE_BUDGET_UNITS_PER_BGP=${PARTIAL_REFINE_BUDGET_UNITS_PER_BGP:-8}
PARTIAL_REFINE_GLOBAL_BUDGET_UNITS=${PARTIAL_REFINE_GLOBAL_BUDGET_UNITS:-1024}
PARTIAL_FULLSCAN_BUDGET_UNITS=${PARTIAL_FULLSCAN_BUDGET_UNITS:-1024}
PARTIAL_FULLSCAN_MAX_SUFFIX_BITS=${PARTIAL_FULLSCAN_MAX_SUFFIX_BITS:-8}
GRANULARITY_CORRECTION=${GRANULARITY_CORRECTION:-1}
GRANULARITY_CORRECTION_FLAG=--granularity-correction
if [[ "$GRANULARITY_CORRECTION" == "0" || "$GRANULARITY_CORRECTION" == "false" || "$GRANULARITY_CORRECTION" == "no" ]]; then GRANULARITY_CORRECTION_FLAG=--no-granularity-correction; fi
MAX_LENGTH=${MAX_LENGTH:-9}
PER_BGP_BUDGET=${PER_BGP_BUDGET:-50}
MAX_GENERATION_ATTEMPTS=${MAX_GENERATION_ATTEMPTS:-150}
GENERATOR_BATCH_SIZE=${GENERATOR_BATCH_SIZE:-1024}
GENERATION_GROUP_SIZE=${GENERATION_GROUP_SIZE:-1024}
FIXED_RAW_BUDGET=${FIXED_RAW_BUDGET:---no-fixed-raw-budget}
TOP_P=${TOP_P:-0.95}
TEMPERATURE=${TEMPERATURE:-1.0}
MODEL_PATH=${MODEL_PATH:-$SCRIPT_DIR/model/Gungnir.pth}
DATASET=${DATASET:-}
SCAN_BANDWIDTH_MBPS=${SCAN_BANDWIDTH_MBPS:-10}
PACKET_BYTES=${PACKET_BYTES:-48}
BATCH_RATE=${BATCH_RATE:-$(awk -v mbps="$SCAN_BANDWIDTH_MBPS" -v bytes="$PACKET_BYTES" 'BEGIN {printf "%d", mbps * 1000000 / (bytes * 8)}')}

fail() { echo "ERROR: $*" >&2; exit 1; }
if [[ "$PYTHON" == */* ]]; then
    [[ -x "$PYTHON" ]] || fail "Python 不可执行: $PYTHON"
else
    command -v "$PYTHON" >/dev/null 2>&1 || fail "Python 不可执行: $PYTHON"
fi
[[ -f "$PIPELINE" ]] || fail "在线微调流水线不存在: $PIPELINE"
[[ -d "$GUNGNIR_ROOT" ]] || fail "Gungnir 运行时目录不存在: $GUNGNIR_ROOT"
[[ -s "$INPUT" ]] || fail "输入不存在或为空: $INPUT"
[[ -f "$MODEL_PATH" ]] || fail "模型权重不存在: $MODEL_PATH"
if [[ -n "$DATASET" && ! -s "$DATASET" ]]; then
    fail "训练数据不存在或为空: $DATASET"
fi
if [[ ! -s "$(dirname "$MODEL_PATH")/vocab.pkl" && -z "$DATASET" ]]; then
    fail "模型目录缺少 vocab.pkl 且未设置 DATASET: $(dirname "$MODEL_PATH")/vocab.pkl"
fi
[[ -n "$LOCAL_IPV6" ]] || fail "请设置 LOCAL_IPV6 为本机可用的 IPv6 源地址"
command -v zmap >/dev/null 2>&1 || [[ -n "${ZMAP_PATH:-}" ]] || fail "找不到 zmap，请设置 ZMAP_PATH"
ZMAP_PATH=${ZMAP_PATH:-${GUNGNIR_ZMAP_PATH:-$(command -v zmap)}}
[[ -x "$ZMAP_PATH" ]] || fail "ZMap 不可执行: $ZMAP_PATH"
[[ -s "$GUNGNIR_ROOT/data/latestv6.dat" ]] || fail "缺少 pyasn 数据库: $GUNGNIR_ROOT/data/latestv6.dat"
ip -6 addr show dev "$INTERFACE" | grep -F "inet6 $LOCAL_IPV6/" >/dev/null \
    || fail "$INTERFACE 上未配置 $LOCAL_IPV6"
sudo -n true || fail "sudo -n 不可用"

LOCK_DIR=${LOCK_DIR:-/run/lock}
mkdir -p "$LOCK_DIR"
exec 8>"$LOCK_DIR/gungnir_async_feedback_pipeline.lock"
flock -n 8 || fail "另一个异步反馈任务正在运行"
exec 7>"$LOCK_DIR/gungnir_feedback_pipeline.lock"
flock -n 7 || fail "另一个反馈流水线正在运行"
exec 9>"$LOCK_DIR/gungnir_run_week.lock"
echo "WAITING_FOR_WEEKLY_SCAN run_id=$RUN_ID"
flock 9

mkdir -p "$OUTPUT_ROOT"
LOG_FILE="$OUTPUT_ROOT/$RUN_ID.log"
exec > >(tee -a "$LOG_FILE") 2>&1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PIPELINE_ARGS=(
    --input "$INPUT"
    --output-dir "$OUTPUT_ROOT"
    --run-id "$RUN_ID"
    --gungnir-root "$GUNGNIR_ROOT"
    --local-ipv6 "$LOCAL_IPV6"
    --interface "$INTERFACE"
    --zmap-path "$ZMAP_PATH"
    --model-path "$MODEL_PATH"
    --device "${DEVICE:-auto}"
    --generator-batch-size "$GENERATOR_BATCH_SIZE"
    --generation-group-size "$GENERATION_GROUP_SIZE"
    --max-length "$MAX_LENGTH"
    --top-p "$TOP_P"
    --temperature "$TEMPERATURE"
    --seed 0
    --per-bgp-budget "$PER_BGP_BUDGET"
    --max-generation-attempts "$MAX_GENERATION_ATTEMPTS"
    "$FIXED_RAW_BUDGET"
    --max-idle-passes 16
    --scan-batch-candidates 100000
    --scan-max-wait "$SCAN_MAX_WAIT"
    --queue-capacity 200000
    "$MIXED_SCAN"
    --zmap-workers "$ZMAP_WORKERS"
    "$DECODE_DEDUP"
    "$KV_CACHE_FLAG"
    "$ONLINE_FINETUNE"
    --online-batch-size "$ONLINE_BATCH_SIZE"
    --online-learning-rate "$ONLINE_LEARNING_RATE"
    --online-steps "$ONLINE_STEPS"
    --online-gradient-clip "$ONLINE_GRADIENT_CLIP"
    "$ONLINE_FLUSH_PARTIAL"
    "$ONLINE_CHECKPOINTS"
    --online-min-suffix-bits "$ONLINE_MIN_SUFFIX_BITS"
    --response-threshold "$RESPONSE_THRESHOLD"
    "$GRANULARITY_CORRECTION_FLAG"
    "$PARTIAL_REFINE_FLAG"
    --partial-refine-min-hits "$PARTIAL_REFINE_MIN_HITS"
    --partial-refine-max-depth "$PARTIAL_REFINE_MAX_DEPTH"
    --partial-refine-max-children-per-node "$PARTIAL_REFINE_MAX_CHILDREN_PER_NODE"
    --partial-refine-budget-units-per-bgp "$PARTIAL_REFINE_BUDGET_UNITS_PER_BGP"
    --partial-refine-global-budget-units "$PARTIAL_REFINE_GLOBAL_BUDGET_UNITS"
    --partial-fullscan-budget-units "$PARTIAL_FULLSCAN_BUDGET_UNITS"
    --partial-fullscan-max-suffix-bits "$PARTIAL_FULLSCAN_MAX_SUFFIX_BITS"
    --batch-rate "$BATCH_RATE"
    --bgp-rate 10
    --as-rate 0
    --batch-targets 0
)
if [[ -n "$DATASET" ]]; then
    PIPELINE_ARGS+=(--dataset "$DATASET")
fi

"$PYTHON" "$PIPELINE" "${PIPELINE_ARGS[@]}"

printf 'COMPLETE summary=%s/summary.json events=%s/events.jsonl online=%s/online_finetune/online_finetune.jsonl log=%s\n' \
    "$WORK_DIR" "$WORK_DIR" "$WORK_DIR" "$LOG_FILE"
