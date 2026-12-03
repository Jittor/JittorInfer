#!/bin/bash
# Config-driven launcher: 一个 JSON 同时驱动前端与后端。
#   用法: run-server.sh [backend/config/xxx.json]
#
# config 里本脚本消费的键：
#   frontend.served_model_name            — OpenAI API 里的模型名（缺省：模型路径 basename）
#   frontend.host                         — OpenAI HTTP 监听地址（缺省 127.0.0.1）
#   frontend.port                         — OpenAI HTTP 端口（缺省 8000）
#   frontend.engine_ready_timeout_secs    — 前端等引擎 READY 的每阶段超时（缺省 1800；
#                                           大图编译慢时调大；HELLO/READY 两阶段各自计时）
#   frontend.tool_call_parser             — 显式传给前端 --tool-call-parser（可选）
#   frontend.reasoning_parser             — 显式传给前端 --reasoning-parser（可选）
#   frontend.default_chat_template_kwargs — 传给前端 --default-chat-template-kwargs（可选）
#   transport.handshake_address           — 前后端 ZMQ 握手地址（缺省 tcp://127.0.0.1:29550）
#   engine.tensor_parallel_size           — TP 大小（缺省 1）；>1 时经 script/mpirun-ge.py
#                                           用 HMPI 启动 N 个 rank，卡号取 DEVICES 或 ASCEND_RT_VISIBLE_DEVICES。
#
# 环境变量覆盖（优先级：环境变量 > config.frontend.* > 前端默认行为）：
#   TOOL_CALL_PARSER / REASONING_PARSER / CHAT_TEMPLATE_KWARGS
set -e

BACKEND_CONFIG="${1:-backend/config/example_qwen3_server.json}"

config_vars="$(python3 script/config.py "$BACKEND_CONFIG")" || {
  echo "failed to parse backend config: $BACKEND_CONFIG" >&2
  exit 1
}
eval "$config_vars"

TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-$CFG_TOOL_CALL_PARSER}"
REASONING_PARSER="${REASONING_PARSER:-$CFG_REASONING_PARSER}"
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-$CFG_CHAT_TEMPLATE_KWARGS}"

FRONTEND_ARGS=(
  serve "$MODEL"
  --served-model-name "$SERVED_NAME"
  --enable-prompt-tokens-details=true
  --host "$HOST"
  --port "$PORT"
  --engine-ready-timeout-secs "$READY_TIMEOUT"
  --data-parallel-size 1
  --data-parallel-size-local 0
  --handshake-port "$HANDSHAKE_PORT"
)
if [ -n "$TOOL_CALL_PARSER" ]; then
  FRONTEND_ARGS+=(--tool-call-parser "$TOOL_CALL_PARSER")
fi
if [ -n "$REASONING_PARSER" ]; then
  FRONTEND_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [ -n "$CHAT_TEMPLATE_KWARGS" ]; then
  FRONTEND_ARGS+=(--default-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
fi

echo "=== config=$BACKEND_CONFIG model=$MODEL served=$SERVED_NAME host=$HOST port=$PORT tp=$TP tool_parser=${TOOL_CALL_PARSER:-auto} reasoning_parser=${REASONING_PARSER:-auto} ==="

echo "=== Starting Rust frontend ==="
(cd rust-frontend && exec ./target/release/vllm-rs "${FRONTEND_ARGS[@]}") &
FRONTEND_PID=$!

sleep 2

echo "=== Starting backend ==="
if [ "$TP" -gt 1 ]; then
  python3 script/mpirun-ge.py "$TP" -- ./build/backend/engine_server "$BACKEND_CONFIG" &
else
  # Direct TP=1 launch without mpirun gets pinned to CPU 0 by HMPI unless unbound.
  OMPI_MCA_hwloc_base_binding_policy="${OMPI_MCA_hwloc_base_binding_policy:-none}" \
    ./build/backend/engine_server "$BACKEND_CONFIG" &
fi
BACKEND_PID=$!

cleanup() {
  kill "$FRONTEND_PID" "$BACKEND_PID" 2>/dev/null || true
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

set +e
wait -n "$FRONTEND_PID" "$BACKEND_PID"
EXIT_CODE=$?
cleanup
wait "$FRONTEND_PID" "$BACKEND_PID" 2>/dev/null
exit "$EXIT_CODE"
