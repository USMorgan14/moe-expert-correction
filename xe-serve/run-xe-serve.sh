#!/bin/bash
# xe-serve (EXL3 4.17-bit Qwen4) across the B580 + B50 as a pipeline, in WSL. Started by run-xe-serve.ps1 (LLM Server).
# $1 = context (--max-seq), $2 = port, $3 = model folder under ~/xe-serve-test/models (default: the 4.17-bit stock model). Measured 30 Dec: 98.7 tok/s decode (thinking off), 90 with thinking, ~4,500 prompt tok/s.
ctx=${1:-32768}; port=${2:-8080}; model=${3:-Qwen4-35B-A3B-exl3-4.17}
B=$HOME/xe-serve-test/release-v0.19.0/bin/xe-serve-v0.19.0-linux-x86_64
M=$HOME/xe-serve-test/models/$model
P=$HOME/xe-serve-test/models/Qwen4-35B-A3B-PLE
for f in "$B/bin/xe-serve" "$M/config.json" "$P/ngram_lm4_row128.bin" "$P/qwen4_mtp_1207_xebit4.safetensors"; do
  [ -e "$f" ] || { echo "Not found in WSL: $f"; exit 1; }
done
# WSL limits one GPU buffer to 1 GiB; 4 GiB works, 12 GiB made the model output nonsense (28 Dec)
export NEOReadDebugKeys=1 OverrideMaxMemAllocSizeMb=4095
# graph replay crashes Intel's WSL memory manager (wddm_memory_manager.cpp line 896)
export XE_NO_PP_REPLAY=1
# WSL's default memory (half of RAM) leaves little room once the 9.5 GiB table is pinned
export XE_HOST_PIN_HEADROOM_MB=1024
cd "$B" || exit 1
echo "xe-serve: $model, pipeline over both GPUs, MTP 4, ${ctx} context, port ${port}"
# Keep-alive: after ~2.5 min idle in WSL the next long request came out as "!!!!" or failed with
# "Level Zero error 0x70000001" (device lost); a 10 s gap was fine (30 Dec). So while the server runs, send a
# 1-token request every ${XE_KEEPALIVE_SEC:-30} s whenever no request is running. 0 turns it off.
ka=${XE_KEEPALIVE_SEC:-30}
if [ "$ka" -gt 0 ]; then
  srv=$$   # exec below keeps this PID, so the loop ends with the server
  (
    sleep 60
    while kill -0 "$srv" 2>/dev/null; do
      sleep "$ka"
      busy=$(curl -s -m 5 "http://127.0.0.1:${port}/metrics" | awk '/^xe_serve_num_requests_(running|waiting) /{s+=$2} END{print s+0}')
      if [ "$busy" = "0" ]; then
        curl -s -m 30 -o /dev/null -H 'Content-Type: application/json' \
          -d '{"model":"keepalive","max_tokens":1,"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}' \
          "http://127.0.0.1:${port}/v1/chat/completions"
      fi
    done
  ) >/dev/null 2>&1 &
fi
exec stdbuf -oL -eL ./bin/xe-serve serve --model "$M" --ngram-table "$P/ngram_lm4_row128.bin" --ngram-residency "${XE_NGRAM_RESIDENCY:-nvme}" --ngram-cache-mb "${XE_NGRAM_CACHE_MB:-1024}" \
  --devices all --pp auto --mtp-weights "$P/qwen4_mtp_1207_xebit4.safetensors" --mtp-k 4 \
  --kv-quant int8 --max-seq "$ctx" --no-vision --host 127.0.0.1 --port "$port" ${XE_EXTRA_ARGS:-} 2>&1