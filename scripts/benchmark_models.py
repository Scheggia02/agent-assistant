"""Compare local Ollama models with no system message or assistant persona."""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from httpx import HTTPError
from ollama import Client, ResponseError

from agent_assistant.config import OLLAMA_HOST, QWEN_9B, QWEN_Q4, QWEN_Q6, model_options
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


def measure(client, model, case, options=OPTIONS, thinking=False):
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
        model=model, messages=messages, stream=True, think=thinking, options=options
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


def timer_check(client, model, options=OPTIONS, thinking=False):
    # Inspect the request only. Never execute model-generated calls.
    try:
        result = client.chat(
            model=model,
            think=thinking,
            options=options,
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


def benchmark(client, model, options=OPTIONS, thinking=False):
    start = perf_counter()
    client.chat(
        model=model,
        messages=[{"role": "user", "content": "Say OK."}],
        options=options,
        think=thinking,
    )
    warmup = perf_counter() - start
    rows = [measure(client, model, case, options, thinking) for case in CASES]
    timer = timer_check(client, model, options, thinking)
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


def qwen_pair(installed):
    # Match tags without case sensitivity, but send Ollama its exact installed names.
    names = {name.lower(): name for name in installed if name}
    q4 = names.get(QWEN_Q4.lower(), QWEN_Q4)
    q6 = names.get(QWEN_Q6.lower(), QWEN_Q6)
    default = installed.get(names.get(QWEN_9B))
    if default and default.details and default.details.quantization_level == "Q4_K_M":
        q4 = default.model
    return q4, q6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--qwen",
        choices=("chat", "think", "study-light", "study-heavy"),
        help="Compare Qwen 3.5 9B Q4 and Q6. Use study-light for a short comparison or study-heavy for full coverage.",
    )
    mode.add_argument(
        "--study",
        choices=("light", "heavy"),
        help="Score installed models on the study questions.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        metavar="TAG",
        help="One or more Ollama model tags for --study.",
    )
    parser.add_argument(
        "--think", action="store_true", help="Enable thinking for all study questions."
    )
    parser.add_argument(
        "--uncapped", action="store_true", help="Remove the study output token limit."
    )
    args = parser.parse_args()
    if bool(args.study) != bool(args.models):
        parser.error("Use --study light|heavy together with --models TAG [TAG ...].")
    study = args.study or {"study-light": "light", "study-heavy": "heavy"}.get(
        args.qwen
    )
    if args.think and not study:
        parser.error("--think requires a study benchmark.")
    if args.uncapped and not study:
        parser.error("--uncapped requires a study benchmark.")
    thinking = args.think or args.qwen == "think"
    options = OPTIONS
    report = REPORT
    models = MODELS
    client = Client(host=OLLAMA_HOST, timeout=180, trust_env=False)
    results = []
    try:
        installed = {item.model: item for item in client.list().models}
        if args.qwen or study:
            options = {
                **model_options(QWEN_9B, thinking),
                "seed": 42,
                "num_predict": 2048 if thinking else 192,
            }
            if args.uncapped:
                options["num_predict"] = -1
        if args.models:
            names = {name.lower(): name for name in installed}
            models = []
            for tag in args.models:
                key = tag.lower()
                models.append(names.get(key, names.get(key + ":latest", tag)))
            if len(set(models)) != len(models):
                parser.error("Each model must appear only once.")
        elif args.qwen:
            models = qwen_pair(installed)
            report = REPORT.with_name(f"qwen-{args.qwen}.json")
            for name, precision in zip(models, ("Q4_K_M", "Q6_K"), strict=True):
                item = installed.get(name)
                if item and (
                    not item.details or item.details.quantization_level != precision
                ):
                    actual = item.details.quantization_level if item.details else None
                    print(f"{name}: expected {precision}, got {actual or 'unknown'}.")
                    return 1
        missing = [m for m in models if m not in installed]
        if missing:
            print(
                "Missing models. Install with "
                + " && ".join(f"ollama pull {m}" for m in missing)
            )
            if args.qwen or study:
                return 1
        if study:
            if __package__:
                from .benchmark_study import run_study
            else:
                from benchmark_study import run_study

            return run_study(
                client,
                models,
                installed,
                options,
                light=study == "light",
                thinking=thinking,
                custom=bool(args.models),
            )
        for model in models:
            if model not in installed:
                continue
            print(f"Testing {model} ...", flush=True)
            try:
                result = benchmark(client, model, options, thinking)
                result["digest"] = installed[model].digest
                results.append(result)
                report.parent.mkdir(exist_ok=True)
                report.write_text(
                    json.dumps(
                        {"options": options, "thinking": thinking, "results": results},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except (HTTPError, ResponseError, ValueError) as error:
                print(f"{model} failed: {error}")
            finally:
                client.generate(model=model, keep_alive=0)
        if results:
            width = max(21, max(len(r["model"]) for r in results))
            print(
                f"{'Model':{width}} Checks    First text    First sentence    Tokens/s"
            )
            for r in sorted(results, key=lambda x: (-x["passed"], x["sentence"])):
                rate = f"{r['tokens_s']:.1f}" if r["tokens_s"] else "n/a"
                print(
                    f"{r['model']:{width}} {r['passed']}/{r['total']}       {r['first']:.2f}s         {r['sentence']:.2f}s             {rate}"
                )
            print(f"Raw answers for conversation review saved in {report}")
        return 0 if len(results) == len(models) else 1
    except KeyboardInterrupt:
        print("Benchmark stopped.")
        return 130
    except (ConnectionError, HTTPError, ResponseError) as error:
        print(
            f"Ollama request failed at {OLLAMA_HOST}. {error}",
            file=sys.stderr,
        )
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
