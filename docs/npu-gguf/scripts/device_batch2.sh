#!/system/bin/sh
cd /data/local/tmp/hearth-r5-npu-gguf
M=/data/local/tmp/hearth-r5-npu-gguf/models
OUT=/data/local/tmp/hearth-r5-npu-gguf/bench_batch2.txt
: > $OUT
echo "=== list-devices ===" >> $OUT
sh runner.sh ./llama-bench --list-devices >> $OUT 2>&1
echo "=== CPU baseline: -dev HTP0 -ngl 0 (model+ops on CPU) Qwen0.5B Q4_0 ===" >> $OUT
sh runner.sh timeout 200 ./llama-bench -m $M/qwen2.5-0.5b-instruct-q4_0.gguf -p 128 -n 64 -ngl 0 -dev HTP0 -r 3 >> $OUT 2>&1; echo "rc=$?" >> $OUT
echo "=== CPU baseline: -dev HTP0 -ngl 0 Llama-3.2-1B Q4_0 ===" >> $OUT
sh runner.sh timeout 200 ./llama-bench -m $M/Llama-3.2-1B-Instruct-Q4_0.gguf -p 128 -n 64 -ngl 0 -dev HTP0 -r 3 >> $OUT 2>&1; echo "rc=$?" >> $OUT
echo "=== llama-completion HTP0 Qwen0.5B Q5_0 ===" >> $OUT
sh runner.sh timeout 120 ./llama-completion -m $M/qwen2.5-0.5b-instruct-q5_0.gguf -p "What is the capital of France? Answer briefly." -n 32 -ngl 99 --device HTP0 -no-cnv >> $OUT 2>&1; echo "rc=$?" >> $OUT
echo "=== llama-completion HTP0 Llama1B Q4_0 ===" >> $OUT
sh runner.sh timeout 120 ./llama-completion -m $M/Llama-3.2-1B-Instruct-Q4_0.gguf -p "What is the capital of France? Answer briefly." -n 32 -ngl 99 --device HTP0 -no-cnv >> $OUT 2>&1; echo "rc=$?" >> $OUT
echo BATCH2_DONE >> $OUT
