#!/usr/bin/env bash
# Isolate the HIP build from uv's normal CPU/CUDA installation.
set -euo pipefail
cd "$(dirname "$0")/.."
py="$PWD/.venv/bin/python"
cache="$PWD/cache/rocm"
runtime=/usr/local/lib/ollama/rocm_v7_2
# Probe in a separate process so a broken HIP installation cannot poison CPU startup.
if [[ ${1:-} == auto ]]; then
    if [[ ! -f "$cache/ready-4.9.3" ]] || ! timeout 10 bash "$PWD/scripts/rocm.sh" check; then
        echo "ROCm unavailable or not set up. Using Whisper CPU INT8." >&2
        WHISPER_ROCM=0 exec "$py" -m agent_assistant "${@:2}"
    fi
fi
export HF_HUB_OFFLINE=1

fetch() {
    local url=$1 file=$2 sha=$3
    if ! echo "$sha  $file" | sha256sum --check --status 2>/dev/null; then
        curl -fsSL --retry 2 "$url" -o "$file.part"
        echo "$sha  $file.part" | sha256sum --check
        mv "$file.part" "$file"
    fi
}

setup() (
    mkdir -p "$cache"
    cd "$cache"
    fetch https://github.com/OpenNMT/CTranslate2/releases/download/v4.9.3/rocm-python-wheels-Linux.zip ct.zip \
        3fb8a7c4db333506391e7963d6aab21d2c25857716e9a7ce407601fb3569355d
    unzip -joq ct.zip '*cp311-cp311*.whl'
    unzip -oq ctranslate2-4.9.3-cp311-cp311*.whl -d ct2
    # Extract the two missing ROCm libraries locally. No package scripts run.
    base=https://repo.radeon.com/rocm/apt/7.2.1/pool/main
    for package in h/hiprand/hiprand_3.1.0.70201-81~24.04_amd64.deb r/rocrand/rocrand_4.2.0.70201-81~24.04_amd64.deb; do
        case "$package" in
            h/*) digest=97166585bb13859cbf24ddc484a7808a923c52a45839213f8d0faa79a9b10f7a ;;
            r/*) digest=e818b30ca3e6b6518810b904910fa7fbb8d15d55bd2d88a2d597287d9f554f39 ;;
        esac
        file=${package##*/}
        fetch "$base/$package" "$file" "$digest"
        ar p "$file" data.tar.xz | tar -xJ --no-same-owner
    done
    touch ready-4.9.3
)

case "${1:-test}" in
    test) TEST_ROCM=1 exec "$py" scripts/benchmark_whisper.py ;;
    gpu-test|run|check|auto) ;;
    *) echo "Usage: bash scripts/rocm.sh [test|check|run|auto]" >&2; exit 2 ;;
esac
[[ -f "$runtime/libamdhip64.so.7" ]] || { echo "Missing Ollama ROCm 7.2 runtime at $runtime" >&2; exit 1; }
[[ -f "$cache/ready-4.9.3" ]] || setup
export LD_LIBRARY_PATH="$cache/opt/rocm-7.2.1/lib:$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$cache/ct2${PYTHONPATH:+:$PYTHONPATH}"
if [[ $1 == auto ]]; then
    echo "Using Whisper ROCm FP16."
    WHISPER_ROCM=1 exec "$py" -m agent_assistant "${@:2}"
fi
"$py" -c '
from pathlib import Path
import ctranslate2 as ct
if not Path(ct.__file__).is_relative_to(Path("cache/rocm/ct2").resolve()):
    raise SystemExit("Incorrect CTranslate2 package loaded")
print("CTranslate2", ct.__version__, "ROCm loaded", flush=True)
if not ct.get_cuda_device_count():
    raise SystemExit("No ROCm GPU visible. Check access to /dev/kfd and /dev/dri/render*.")
if "float16" not in ct.get_supported_compute_types("cuda"):
    raise SystemExit("GPU does not advertise FP16")
'
case "$1" in
    gpu-test) exec "$py" scripts/benchmark_whisper.py cuda ;;
    run) WHISPER_ROCM=1 exec "$py" -m agent_assistant "${@:2}" ;;
esac
