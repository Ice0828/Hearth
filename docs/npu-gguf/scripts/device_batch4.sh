#!/system/bin/sh
cd /data/local/tmp/hearth-r5-npu-gguf
M=/data/local/tmp/hearth-r5-npu-gguf/models
D=/data/local/tmp/hearth-r5-npu-gguf
for fa in on off; do
  echo "=== Qwen0.5B Q5_0 HTP0 -fa $fa -p 512 -n 64 ==="
  sh runner.sh timeout 200 ./llama-bench -m $M/qwen2.5-0.5b-instruct-q5_0.gguf -p 512 -n 64 -ngl 99 -dev HTP0 -fa $fa -r 2 -o csv 2>/dev/null
done
echo "=== Qwen0.5B Q5_0 HTP0 -p 128 -n 64 -r 1 -o csv (with -b 2048 default) ==="
sleep 3
