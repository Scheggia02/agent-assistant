#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models/wake
cd models/wake
base=https://github.com/dscripka/openWakeWord/releases/download/v0.5.1
if [[ ! -s silero_vad.onnx ]]; then
    curl -fsSL "$base/silero_vad.onnx" -o silero_vad.part
    mv silero_vad.part silero_vad.onnx
fi
model=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
curl -fsSL "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$model.tar.bz2" -o "$archive"
echo "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a  $archive" | sha256sum -c -
tar -xjf "$archive"
