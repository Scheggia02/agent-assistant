"""Measure complete, warm wake-mode transcriptions on identical in-memory audio."""

import os
import subprocess
import sys
from statistics import median
from time import perf_counter

import numpy as np

from agent_assistant.audio_config import MODEL_ROOT, SPEECH_HZ, WHISPER_THREADS
from agent_assistant.hardware import prepare_runtime, whisper_backend


def benchmark(device, audio):
    from agent_assistant.speech_recognizer import SpeechRecognizer

    gpu = device == "cuda"  # CTranslate2's HIP build uses the CUDA API name.
    precision = "float16" if gpu else "int8"
    label = "CPU INT8"
    if gpu:
        label = "CUDA FP16" if sys.platform == "win32" else "ROCm FP16"
    recognizer = SpeechRecognizer(
        device=device,
        compute_type=precision,
        cpu_threads=WHISPER_THREADS,
    )
    engine = recognizer.model.model
    if engine.device != device or engine.compute_type != (
        "float16" if gpu else "int8_float32"
    ):
        raise RuntimeError(f"Unexpected backend: {engine.device} {engine.compute_type}")
    recognizer.transcribe(audio, vad_filter=False)  # warm up
    timings = []
    for _ in range(3):
        start = perf_counter()
        text = recognizer.transcribe(audio, vad_filter=False)
        timings.append(perf_counter() - start)
        if not text:
            raise RuntimeError(f"{label} returned an empty transcript")
        print(f"{label} {timings[-1]:.3f}s | {text}", flush=True)
    print(f"{label} median {median(timings):.3f}s", flush=True)


def main():
    if sys.platform == "win32":
        prepare_runtime()
    from agent_assistant.speech_recognizer import TURBO_MODEL

    if len(sys.argv) > 1:
        benchmark(sys.argv[1], np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32))
        return

    from agent_assistant.audio import resample_speech
    from agent_assistant.pocket import PocketEngine

    question = "What is the capital of Italy?"
    samples, rate = PocketEngine(MODEL_ROOT / "pocket", "alba").render(question)
    audio = resample_speech(samples, rate)
    audio = np.pad(audio, (3200, 15360)).astype(np.float32)
    data = audio.tobytes()
    print(f"{TURBO_MODEL} | {len(audio) / SPEECH_HZ:.2f}s | {question}", flush=True)
    subprocess.run([sys.executable, __file__, "cpu"], input=data, check=True)
    if sys.platform == "win32":
        if whisper_backend() == "CUDA":
            subprocess.run([sys.executable, __file__, "cuda"], input=data, check=True)
        else:
            print("CUDA FP16 unavailable. Only CPU was benchmarked.")
    elif os.environ.get("TEST_ROCM") == "1":
        result = subprocess.run(
            ["bash", "scripts/rocm.sh", "gpu-test"], input=data, check=False
        )
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
