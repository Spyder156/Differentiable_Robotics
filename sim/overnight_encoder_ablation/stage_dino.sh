#!/usr/bin/env bash
set -euo pipefail
root=/workspace/encoder_ablation
hub=/workspace/aktok/hf/hub
blob="$hub/blobs/1b/1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065"
revision=f9e44c814b77203eaa57a6bdbbd535f21ede1415
expected=d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841
mkdir -p "$(dirname "$blob")"
if [[ ! -s "$blob" ]];then
 curl --fail --location --silent --show-error --retry 3 --max-time 420 "https://huggingface.co/facebook/dinov2-base/resolve/$revision/model.safetensors" -o "$blob.part"
 echo "$expected  $blob.part" | sha256sum --quiet -c -
 mv "$blob.part" "$blob"
fi
echo "$expected  $blob" | sha256sum -c - >"$root/dino_source.sha256"

