#!/bin/bash
# Resume-capable downloader for the snapdragon-toolchain arm64-android:v0.8 amd64 layers.
set -u
cd /home/cww/Downloads/npu-gguf/oci
REPO=snapdragon-toolchain/arm64-android
jq -r '.layers[] | "\(.size) \(.digest)"' /tmp/ghcr_amd64.json | while read sz dg; do
  [ "$sz" -lt 1000 ] && continue
  short=$(echo "$dg" | cut -d: -f2 | cut -c1-12)
  f="blob-$short.tgz"
  if [ -s "$f" ] && [ "$(stat -c %s "$f")" = "$sz" ]; then echo "have $f"; continue; fi
  for try in $(seq 1 80); do
    cur=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    if [ "$cur" -ge "$sz" ]; then mv "$f.part" "$f"; break; fi
    TOK=$(timeout 60 curl -sf "https://ghcr.io/token?scope=repository:$REPO:pull&service=ghcr.io" | jq -r .token)
    echo "fetch $f try $try at $cur/$sz $(date +%T)"
    timeout 600 curl -sS -L -C - -H "Authorization: Bearer $TOK" "https://ghcr.io/v2/$REPO/blobs/$dg" -o "$f.part"; rc=$?
    new=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    echo "  rc=$rc now $new $(date +%T)"
    if [ "$new" = "$sz" ]; then mv "$f.part" "$f"; break; fi
    if [ "$new" = "$cur" ]; then sleep 3; fi
  done
  echo "done $f $(stat -c %s "$f" 2>/dev/null)/$sz"
done
echo ALL_DONE
