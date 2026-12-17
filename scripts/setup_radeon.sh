#!/usr/bin/env bash
# Install the tested Fedora laptop settings without editing the vendor service.
set -euo pipefail
cd "$(dirname "$0")/.."
dropin=/etc/systemd/system/ollama.service.d/90-agent-assistant.conf
boot=/etc/tmpfiles.d/agent-assistant-boost.conf
boost=/sys/devices/system/cpu/cpufreq/boost
url=http://127.0.0.1:11434
settings='[Service]
Environment="OLLAMA_IGPU_ENABLE=1"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"'
rule="w $boost - - - - 0"
mode=${1:-apply}

if ! grep -Fq 'AMD Ryzen AI 9 365' /proc/cpuinfo || [[ ! -f $boost ]]; then
    echo "This setup is for the Ryzen AI 9 365 Linux laptop only." >&2
    exit 1
fi

check_file() {
    if [[ -L $1 || ( -e $1 && $(cat "$1") != "$2" ) ]]; then
        echo "Unexpected existing file: $1. Leaving it unchanged." >&2
        exit 1
    fi
}

check_file "$dropin" "$settings"
check_file "$boot" "$rule"
case "$mode" in
    --check)
        printf '%s\n' "$settings" "$rule"
        exit 0 ;;
    apply|--undo) ;;
    *) echo "Use --check, --undo or no argument." >&2; exit 1 ;;
esac
export OLLAMA_HOST=$url
loaded=$(ollama ps)
if [[ $(printf '%s\n' "$loaded" | wc -l) -gt 1 ]]; then
    echo "Close the assistant and wait until ollama ps is empty before restarting Ollama." >&2
    exit 1
fi

if [[ $mode == --undo ]]; then
    sudo rm -f -- "$dropin" "$boot"
    echo 1 | sudo tee "$boost" >/dev/null
else
    sudo mkdir -p "$(dirname "$dropin")"
    printf '%s\n' "$settings" | sudo tee "$dropin" >/dev/null
    printf '%s\n' "$rule" | sudo tee "$boot" >/dev/null
    sudo systemd-tmpfiles --create "$boot"
    [[ $(cat "$boost") == 0 ]] || { echo "Boost is still enabled." >&2; exit 1; }
fi
sudo systemctl daemon-reload
sudo systemctl restart ollama.service
sudo systemctl is-active --quiet ollama.service
mkdir -p cache
report=cache/radeon-setup.log
echo "CPU boost: $(cat "$boost")" | tee "$report"
if [[ $mode == --undo ]]; then
    echo "Removed the laptop settings."
    exit 0
fi
env_vars=$(systemctl show ollama.service -p Environment --value)
for setting in OLLAMA_IGPU_ENABLE=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0; do
    [[ " $env_vars " == *" $setting "* ]] || { echo "Missing $setting" >&2; exit 1; }
    echo "$setting" | tee -a "$report"
done
# One short request to check actual placement, then release the model.
api() { curl --noproxy '*' -fsS --max-time 90 "$url/api/$1" -H 'Content-Type: application/json' -d "$2" >/dev/null; }
curl --noproxy '*' -fsS --retry 5 --retry-connrefused --retry-delay 1 "$url/api/version" >/dev/null
unload() { api generate '{"model":"bonsai-2:latest","keep_alive":0}' || true; }
trap unload EXIT
api chat '{"model":"bonsai-2:latest","messages":[{"role":"user","content":"Say OK."}],"stream":false,"think":false,"options":{"num_thread":10,"num_ctx":4096,"num_predict":2}}'
ollama ps | tee -a "$report"
sudo journalctl -u ollama.service --invocation=0 -o cat --no-pager | grep -E 'offloaded [0-9]+/|flash_attn[[:space:]]+=|K \(q8_0\):|K \(f16\):' | tee -a "$report" || true
grep -Eq 'bonsai-2:latest.*100% GPU[[:space:]]+4096' "$report" || { echo "Check GPU placement." >&2; exit 1; }
