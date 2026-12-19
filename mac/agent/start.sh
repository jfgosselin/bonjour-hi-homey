#!/bin/sh
# Starts llama.cpp (Gemma 4 E4B, 16,384-token context, kept loaded) and the agent; stopping this script stops both.
# The agent answers this network and the tailnet only (agent/bot.py, is_local).
set -eu
cd "$(dirname "$0")/.."
for MODEL in ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/gemma-4-E4B-it-Q4_K_M.gguf; do :; done
llama-server -m "$MODEL" --jinja -c 16384 --host 127.0.0.1 --port 8082 &
LLAMA=$!
trap 'kill $LLAMA ${BOT:-} 2>/dev/null' EXIT
trap 'exit 1' INT TERM
until curl -sf http://127.0.0.1:8082/health >/dev/null; do sleep 1; done
uv run python -m agent.bot -t webrtc --host 0.0.0.0 "$@" &
BOT=$!
wait $BOT
