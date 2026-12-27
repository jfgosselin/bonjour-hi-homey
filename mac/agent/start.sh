#!/bin/sh
# Starts llama.cpp (Gemma 4, 16,384-token context, kept loaded) and the agent; stopping this script stops both.
# The agent answers this network and the tailnet only (agent/bot.py, is_local).
set -eu
cd "$(dirname "$0")/.."
# The first model downloaded wins: Gemma 4 26B (uncensored; 102 of 107 right against 90, but 14 GB: needs a 32 GB Mac),
# else E4B. To go back to E4B, delete the 26B line.
for MODEL in \
    ~/.cache/huggingface/hub/models--SC117--gemma-4-26B-A4B-it-qat-heretic-GGUF/snapshots/*/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
    ~/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/*/gemma-4-E4B-it-Q4_K_M.gguf; do
    [ -f "$MODEL" ] && break
done
# At login the model's drive may not be mounted yet: quit, and launchd starts this again 30 s later.
[ -f "$MODEL" ] || { echo "No model yet: $MODEL"; exit 1; }
# --swa-full: Gemma 4's sliding-window cache could not go back to the shared start of two prompts, so the first
# answer after the warm-up read the whole 4,600-token prompt again (8 s, measured 2026-12-21).
# -np 1: with several slots a conversation could land on an empty one, with the same cost.
# A 250 MB draft model guesses the next words and the 26B checks them: same actions, 0.41 s each instead of 0.57
# (measured 2026-12-27). To turn it off, delete the "for DRAFT" line.
DRAFT=
case $MODEL in *26B-A4B*)
    for DRAFT in ~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-qat-GGUF/snapshots/*/MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf; do :; done
esac
[ -f "$DRAFT" ] || DRAFT=
echo "Model: $MODEL  Draft: ${DRAFT:-none}"
llama-server -m "$MODEL" --jinja -c 16384 -np 1 --swa-full --host 127.0.0.1 --port 8082 \
    ${DRAFT:+-md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0} &
LLAMA=$!
trap 'kill $LLAMA ${BOT:-} 2>/dev/null' EXIT
trap 'exit 1' INT TERM
until curl -sf http://127.0.0.1:8082/health >/dev/null; do
    kill -0 $LLAMA 2>/dev/null || { echo "llama-server stopped"; exit 1; }
    sleep 1
done
uv run python -m agent.bot -t webrtc --host 0.0.0.0 "$@" &
BOT=$!
wait $BOT
