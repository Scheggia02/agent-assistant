"""Compare three local Ollama models with no system message or assistant persona."""

import json
import re
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from ollama import Client, ResponseError

from agent_assistant.config import OLLAMA_HOST
from agent_assistant.hardware import CPU_THREADS

MODELS = ("gemma4:e4b", "bonsai-2:latest", "qwen3.5:9b")
OPTIONS = {
    "num_ctx": 4096,
    "num_thread": CPU_THREADS,
    "temperature": 0,
    "num_predict": 192,
}
REPORT = Path("cache/model-benchmark.json")
BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
CASES = [
    (
        "motivation",
        "I'm exhausted and still have a chapter to study. What should I do?",
        None,
    ),
    (
        "tutoring",
        "Quiz me on mathematical induction, one question at a time. Don't give me the answer.",
        None,
    ),
    (
        "explanation",
        "Explain recursion in two short sentences, with an everyday example.",
        None,
    ),
    ("arithmetic", "What is 3 * 2^4 / 6 + 7? Reply with only the final integer.", "15"),
    (
        "correction",
        "I think 182 + 213 fits into an unsigned byte. Give only the wrapped decimal value.",
        "139",
    ),
    ("format", "Reply with only the word ready in uppercase, no punctuation.", "READY"),
    (
        "recall",
        "What was the room code I mentioned? Reply with only the code.",
        "LIME-73",
    ),
]
TIMER = {
    "type": "function",
    "function": {
        "name": "start_timer",
        "description": "Start a countdown timer.",
        "parameters": {
            "type": "object",
            "properties": {"minutes": {"type": "integer"}},
            "required": ["minutes"],
        },
    },
}


def measure(client, model, case, options=OPTIONS):
    label, prompt, expected = case
    messages = []
    if label == "recall":
        messages = [
            {
                "role": "user",
                "content": "My room code is LIME-73. My desk number is 21.",
            },
            {"role": "assistant", "content": "Got it."},
        ]
    messages.append({"role": "user", "content": prompt})
    start = perf_counter()
    first = sentence = None
    answer = ""
    for chunk in client.chat(
        model=model, messages=messages, stream=True, think=False, options=options
    ):
        answer += chunk.message.content or ""
        elapsed = perf_counter() - start
        if first is None and answer.strip():
            first = elapsed
        if sentence is None and BOUNDARY.search(answer.lstrip()):
            sentence = elapsed
    if not answer.strip():
        raise ValueError(f"No response to {label}")
    return {
        "case": label,
        "prompt": prompt,
        "answer": answer.strip(),
        "first": first,
        "sentence": sentence or elapsed,
        "seconds": elapsed,
        "tokens_s": chunk.eval_count * 1e9 / chunk.eval_duration
        if chunk.eval_duration
        else None,
        "passed": None if expected is None else answer.strip() == expected,
        "truncated": chunk.done_reason == "length",
    }


def timer_check(client, model):
    # Inspect the request only. Never execute model-generated calls.
    try:
        result = client.chat(
            model=model,
            think=False,
            options=OPTIONS,
            tools=[TIMER],
            messages=[{"role": "user", "content": "Start a timer for 25 minutes."}],
        )
    except ResponseError as error:
        return {"passed": False, "error": str(error)}
    calls = [call.function.model_dump() for call in result.message.tool_calls or []]
    passed = (
        len(calls) == 1
        and calls[0]["name"] == "start_timer"
        and calls[0]["arguments"] == {"minutes": 25}
    )
    return {"passed": passed, "calls": calls}


def benchmark(client, model):
    start = perf_counter()
    client.chat(
        model=model,
        messages=[{"role": "user", "content": "Say OK."}],
        options=OPTIONS,
        think=False,
    )
    warmup = perf_counter() - start
    rows = [measure(client, model, case) for case in CASES]
    timer = timer_check(client, model)
    checks = [r["passed"] for r in rows if r["passed"] is not None] + [timer["passed"]]
    rates = [r["tokens_s"] for r in rows if r["tokens_s"] is not None]
    return {
        "model": model,
        "warmup": warmup,
        "results": rows,
        "timer": timer,
        "passed": sum(checks),
        "total": len(checks),
        "first": median(r["first"] for r in rows),
        "sentence": median(r["sentence"] for r in rows if r["passed"] is None),
        "tokens_s": median(rates) if rates else None,
    }


def main():
    client = Client(host=OLLAMA_HOST, timeout=180, trust_env=False)
    results = []
    try:
        installed = {item.model: item.digest for item in client.list().models}
        missing = [m for m in MODELS if m not in installed]
        if missing:
            print(
                "Missing models. Install with "
                + " && ".join(f"ollama pull {m}" for m in missing)
            )
        for model in MODELS:
            if model not in installed:
                continue
            print(f"Testing {model} ...", flush=True)
            try:
                result = benchmark(client, model)
                result["digest"] = installed[model]
                results.append(result)
                REPORT.parent.mkdir(exist_ok=True)
                REPORT.write_text(
                    json.dumps({"options": OPTIONS, "results": results}, indent=2),
                    encoding="utf-8",
                )
            except (ResponseError, ValueError) as error:
                print(f"{model} failed: {error}")
            finally:
                client.generate(model=model, keep_alive=0)
        if results:
            print(
                "Model                 Checks    First text    First sentence    Tokens/s"
            )
            for r in sorted(results, key=lambda x: (-x["passed"], x["sentence"])):
                rate = f"{r['tokens_s']:.1f}" if r["tokens_s"] else "n/a"
                print(
                    f"{r['model']:21} {r['passed']}/{r['total']}       {r['first']:.2f}s         {r['sentence']:.2f}s             {rate}"
                )
            print(f"Raw answers for conversation review saved in {REPORT}")
        return 0 if len(results) == len(MODELS) else 1
    except ConnectionError:
        print(
            f"Cannot reach Ollama at {OLLAMA_HOST}. Start Ollama and retry.",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
