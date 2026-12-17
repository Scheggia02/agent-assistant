"""Compare Bonsai inference settings on Linux without changing the Ollama service."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import monotonic, sleep

import httpx
from ollama import Client, ResponseError

if __package__:
    from .benchmark_models import OPTIONS, measure
    from .benchmark_temperature import Temperatures, ThermalStop
else:
    from benchmark_models import OPTIONS, measure
    from benchmark_temperature import Temperatures, ThermalStop

PROMPTS = [
    "Explain why the sky is blue in three short sentences.",
    "Give me a three-sentence story about a lost robot finding its way home.",
    "Explain recursion in three short sentences with an everyday example.",
]

MODEL = "bonsai-2:latest"
REPORT = Path("cache/gpu-benchmark.json")
HYBRID_REPORT = Path("cache/hybrid-benchmark.json")
# Label, Flash Attention, cache precision, GPU layer count (-1 means auto).
RUNS = [
    ("A baseline", False, "f16", -1),
    ("B flash", True, "f16", -1),
    ("C flash + Q8", True, "q8_0", -1),
    ("D hybrid", False, "f16", 24),
]
HYBRID_RUNS = [
    RUNS[2],
    ("E 30 GPU", True, "q8_0", 30),
    ("F 28 GPU", True, "q8_0", 28),
    ("G 24 GPU", True, "q8_0", 24),
    ("H 20 GPU", True, "q8_0", 20),
]


@contextmanager
def server(flash, cache, service_user, temperatures):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host = f"127.0.0.1:{sock.getsockname()[1]}"
    settings = [
        f"OLLAMA_HOST={host}",
        "OLLAMA_IGPU_ENABLE=1",
        "OLLAMA_NUM_PARALLEL=1",
        f"OLLAMA_FLASH_ATTENTION={int(flash)}",
        f"OLLAMA_KV_CACHE_TYPE={cache}",
        "OLLAMA_DEBUG=1",
        "OLLAMA_NO_CLOUD=1",
    ]
    command = ["/usr/bin/env", *settings, "/usr/local/bin/ollama", "serve"]
    if service_user:
        command = ["sudo", "-H", "-u", "ollama", *command]
    with (
        tempfile.TemporaryFile() as log,
        Client(host="http://" + host, timeout=180, trust_env=False) as client,
    ):
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 90
            while process.poll() is None and monotonic() < deadline:
                try:
                    models = client.list().models
                except (ConnectionError, httpx.ConnectError):
                    sleep(0.2)
                    continue
                if not any(m.model == MODEL for m in models):
                    raise RuntimeError(
                        f"{MODEL} missing from this account's model store."
                    )
                temperatures.cool()
                with temperatures.guard(process):
                    yield client, log
                return
            raise RuntimeError(
                "Temporary Ollama failed to start. Check the service account and sudo access."
            )
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)


def inspect_run(log, flash, cache, layers):
    placement = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    attention = re.findall(r"flash_attn\s*=\s*(\w+)", log)
    types = re.findall(r"K \((\w+)\):.*?V \((\w+)\):", log)
    issues = []
    if not placement:
        issues.append("unknown layer placement")
    else:
        gpu, total = map(int, placement[-1])
        if not (gpu == total > 0 if layers == -1 else 0 < gpu == layers < total):
            issues.append("unexpected layer placement")
    if not attention or attention[-1] not in (
        ("enabled", "1", "true") if flash else ("disabled", "0", "false")
    ):
        issues.append("check Flash Attention")
    if not types or types[-1] != (cache, cache):
        issues.append("check KV cache")
    return {
        "layers": placement[-1] if placement else None,
        "flash": attention[-1:] or None,
        "cache": types[-1:] or None,
        "issues": issues,
    }


def run(label, flash, cache, layers, service_user, temperatures, threads):
    options = {**OPTIONS, "num_gpu": layers, "seed": 42, "num_thread": threads}
    with server(flash, cache, service_user, temperatures) as (client, log):
        client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "Say OK."}],
            think=False,
            options=options,
        )
        rows = [
            measure(client, MODEL, (str(i), prompt, None), options)
            for i, prompt in enumerate(PROMPTS)
        ]
        loaded = client.ps().models[0]
        # Read without moving the writer's file offset.
        lines = os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).decode(
            errors="replace"
        )
        actual = inspect_run(lines, flash, cache, layers)
        evidence = [
            s[:450]
            for s in lines.splitlines()
            if re.search(
                r"offloaded \d+/|flash_attn\s*=|flash attention|K \(\w+\):|KV buffer size|kv cache type",
                s,
                re.IGNORECASE,
            )
        ]
        if any(r["truncated"] for r in rows):
            actual["issues"].append("reply truncated")
        return {
            "label": label,
            "options": options,
            "digest": loaded.digest,
            "requested_flash": flash,
            "requested_cache": cache,
            "actual": actual,
            "evidence": evidence,
            "results": rows,
            "model_mib": round(loaded.size / 2**20),
            "gpu_mib": round(loaded.size_vram / 2**20),
            **{
                key: median(r[key] for r in rows)
                for key in ("first", "sentence", "tokens_s")
            },
        }


def main():
    service_user = "--service-user" in sys.argv
    try:
        with Client(
            host="http://127.0.0.1:11434", timeout=3, trust_env=False
        ) as normal:
            if normal.ps().models:
                print(
                    "Close the assistant and wait for ollama ps to be empty before testing."
                )
                return 1
    except (ConnectionError, httpx.ConnectError):
        pass
    if service_user:
        print(
            "Using sudo only to run temporary Ollama servers as the ollama account.",
            flush=True,
        )
    results = []
    runs, report = (
        (HYBRID_RUNS, HYBRID_REPORT) if "--hybrid" in sys.argv else (RUNS, REPORT)
    )
    trials = [(*item, OPTIONS["num_thread"]) for item in runs]
    if "--thermal" in sys.argv:
        report = Path("cache/thermal-benchmark.json")
        trials = [
            (f"{label} / {threads} threads", flash, cache, layers, threads)
            for threads in (4, OPTIONS["num_thread"])
            for label, flash, cache, layers in HYBRID_RUNS[:2]
        ]
    report.parent.mkdir(exist_ok=True)
    for label, flash, cache, layers, threads in trials:
        temperatures = Temperatures()
        print(f"Testing {label} ...", flush=True)
        try:
            row = run(label, flash, cache, layers, service_user, temperatures, threads)
            print(
                f"{row['sentence']:.2f}s first sentence | {row['tokens_s']:.1f} tok/s | "
                f"{row['model_mib']} MiB total | {row['gpu_mib']} MiB GPU | "
                + (", ".join(row["actual"]["issues"]) or "verified"),
                flush=True,
            )
        except ThermalStop as error:
            row = {"label": label, "error": str(error), "aborted": True}
            print(f"Stopping benchmark: {error}", flush=True)
        except (ResponseError, httpx.HTTPError, ConnectionError, ValueError) as error:
            row = {"label": label, "error": str(error)}
            print(error)
        row["temperatures_c"] = readings = temperatures.summary()
        for device in ("cpu", "gpu"):
            if device in readings:
                print(
                    f"{device.upper()} avg {readings[device]['avg']:.1f}°C, peak {readings[device]['peak']:.1f}°C",
                    flush=True,
                )
        results.append(row)
        report.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if row.get("aborted"):
            break
    print(f"Saved {report}")
    return int(any("error" in row or row["actual"]["issues"] for row in results))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
