#!/system/bin/sh
cd /data/local/tmp/hearth-r5-npu-gguf
M=/data/local/tmp/hearth-r5-npu-gguf/models
D=/data/local/tmp/hearth-r5-npu-gguf
# 1) verbose trace of a tiny HTP0 completion to see which ops go to HTP vs CPU
GGML_HEXAGON_VERBOSE=1 sh runner.sh timeout 120 ./llama-completion -m $M/qwen2.5-0.5b-instruct-q5_0.gguf -p "Hi" -n 4 -ngl 99 --device HTP0 -no-cnv > $D/verbose_trace.txt 2>&1
echo "rc_verbose=$?" >> $D/verbose_trace.txt
# 2) whisper-relevant op tests
for op in "NORM|CPY|GET_ROWS|IM2COL|UNARY" "FLASH_ATTN_EXT"; do
  n=$(echo "$op" | tr '|' '_')
  sh runner.sh timeout 300 ./test-backend-ops -b HTP0 -o "$op" > $D/ops_$n.txt 2>&1
  echo "rc_ops_$n=$?" >> $D/ops_$n.txt
done
echo BATCH3_DONE > $D/batch3_done.txt
