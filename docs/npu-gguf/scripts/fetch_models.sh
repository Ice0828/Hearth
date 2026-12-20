#!/bin/bash
# Download small quantized test models with resume + exact expected sizes.
set -u
D=/home/cww/Downloads/npu-gguf/models
mkdir -p "$D"; cd "$D"
fetch() {
  local url="$1" out="$2" want="$3" cur new
  for try in $(seq 1 80); do
    cur=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
    if [ -s "$out" ] && [ "$(stat -c %s "$out")" = "$want" ]; then echo "have $out"; return; fi
    [ -s "$out" ] && mv "$out" "$out.part"
    if [ "$cur" -ge "$want" ]; then
      if [ "$cur" = "$want" ]; then mv "$out.part" "$out"; echo "ok $out $want"; return; fi
      echo "size mismatch $out.part $cur vs $want"; rm -f "$out.part"; continue
    fi
    echo "fetch $(basename "$out") try=$try at=$cur/$want $(date +%T)"
    timeout 300 curl -sS -L -C - -o "$out.part" "$url" || true
    new=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
    if [ "$new" = "$want" ]; then mv "$out.part" "$out"; echo "ok $out $want"; return; fi
    [ "$new" = "$cur" ] && sleep 3
  done
}
B=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main
fetch $B/qwen2.5-0.5b-instruct-q4_0.gguf qwen2.5-0.5b-instruct-q4_0.gguf 428730208 &
fetch $B/qwen2.5-0.5b-instruct-q5_0.gguf qwen2.5-0.5b-instruct-q5_0.gguf 490475360 &
fetch $B/qwen2.5-0.5b-instruct-q6_k.gguf qwen2.5-0.5b-instruct-q6_k.gguf 650379104 &
wait
fetch https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf Llama-3.2-1B-Instruct-Q4_0.gguf 773025920
echo MODELS_DONE
