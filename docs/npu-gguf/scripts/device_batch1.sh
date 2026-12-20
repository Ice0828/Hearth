#!/system/bin/sh
cd /data/local/tmp/hearth-r5-npu-gguf
M=/data/local/tmp/hearth-r5-npu-gguf/models
OUT=/data/local/tmp/hearth-r5-npu-gguf/bench_batch1.txt
: > $OUT
run() { echo "=== $* ===" >> $OUT; sh runner.sh timeout 200 ./llama-bench "$@" >> $OUT 2>&1; echo "rc=$?" >> $OUT; }
run -m $M/qwen2.5-0.5b-instruct-q4_0.gguf -p 128 -n 64 -ngl 0 -dev CPU -r 3
run -m $M/qwen2.5-0.5b-instruct-q5_0.gguf -p 128 -n 64 -ngl 99 -dev HTP0 -r 3
run -m $M/qwen2.5-0.5b-instruct-q6_k.gguf -p 128 -n 64 -ngl 99 -dev HTP0 -r 3
run -m $M/Llama-3.2-1B-Instruct-Q4_0.gguf -p 128 -n 64 -ngl 99 -dev HTP0 -r 3
run -m $M/Llama-3.2-1B-Instruct-Q4_0.gguf -p 128 -n 64 -ngl 0 -dev CPU -r 3
echo BATCH1_DONE >> $OUT
