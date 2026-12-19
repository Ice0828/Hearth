#!/bin/bash
# Fetch + unpack the Snapdragon Toolchain OCI image ghcr.io/snapdragon-toolchain/arm64-android:v0.8
# WITHOUT docker/podman/skopeo: anonymous GHCR token + registry v2 API + resume curl + tar.
# Host: Arch x86_64; image manifest selected: linux/amd64 (native, no qemu needed).
# Usage: bash extract_toolchain.sh /home/cww/Downloads/npu-gguf
set -euo pipefail
ROOT="${1:-/home/cww/Downloads/npu-gguf}"
OCI="$ROOT/oci"; FS="$ROOT/rootfs"
mkdir -p "$OCI" "$FS"
REPO=snapdragon-toolchain/arm64-android
TAG=v0.8
if [ ! -s "$OCI/manifest_amd64.json" ]; then
  TOK=$(curl -sf "https://ghcr.io/token?scope=repository:$REPO:pull&service=ghcr.io" | jq -r .token)
  IDX="$OCI/index.json"
  curl -sf -H "Authorization: Bearer $TOK" \
    -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json" \
    "https://ghcr.io/v2/$REPO/manifests/$TAG" -o "$IDX"
  AMD_DIGEST=$(jq -r '.manifests[] | select(.platform.os=="linux" and .platform.architecture=="amd64") | .digest' "$IDX")
  curl -sf -H "Authorization: Bearer $TOK" \
    -H "Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json" \
    "https://ghcr.io/v2/$REPO/manifests/$AMD_DIGEST" -o "$OCI/manifest_amd64.json"
fi
jq -r '.layers[] | "\(.size) \(.digest)"' "$OCI/manifest_amd64.json" | while read -r sz dg; do
  [ "$sz" -lt 1000 ] && continue     # skip tiny config/attestation-ish layers
  short=$(echo "$dg" | cut -d: -f2 | cut -c1-12)
  f="$OCI/blob-$short.tgz"
  if [ ! -s "$f" ] || [ "$(stat -c %s "$f")" != "$sz" ]; then
    for try in $(seq 1 80); do
      cur=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
      [ "$cur" -ge "$sz" ] && { mv "$f.part" "$f"; break; }
      TOK=$(curl -sf "https://ghcr.io/token?scope=repository:$REPO:pull&service=ghcr.io" | jq -r .token)
      echo "fetch $short try=$try at=$cur/$sz"
      # GHCR drops long single connections (curl 56 "Unexpected TLS EOF"); resume with -C -
      timeout 600 curl -sS -L -C - -H "Authorization: Bearer $TOK" \
        "https://ghcr.io/v2/$REPO/blobs/$dg" -o "$f.part" || true
      new=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
      [ "$new" = "$sz" ] && { mv "$f.part" "$f"; break; }
      [ "$new" = "$cur" ] && sleep 3
    done
  fi
  echo "extract $f"; tar -xzf "$f" -C "$FS"
done
echo "rootfs ready: $FS"; du -sh "$FS"
