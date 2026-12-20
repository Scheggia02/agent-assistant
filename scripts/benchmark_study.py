"""Resumable study comparison. All models see the same questions and seeds."""

import json
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median

from ollama import ResponseError

if __package__:
    from .benchmark_temperature import StudyMonitor, ThermalStop
    from .study_cases import QUESTIONS, TOOL_CASES, TOOLS
else:
    from benchmark_temperature import StudyMonitor, ThermalStop
    from study_cases import QUESTIONS, TOOL_CASES, TOOLS

SEEDS = (42, 73)
CONVERSATION = [
    "I spent all afternoon debugging and finally fixed it. Chat with me casually about that in 100 words.",
    "I have an exam tomorrow and I'm tired. Help me decide what to do next in about 100 words.",
    "Explain recursion to a friend using an everyday example in about 100 words.",
]
REPORT = Path("cache/qwen-study.json")
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": kind}},
                "required": [arg],
            },
        },
    }
    for name, (description, arg, kind) in TOOLS.items()
]


def cases(*, light=False):
    # Spread the light sample across each topic, including all three tools.
    step = 2 if light else 1
    for category, questions in QUESTIONS.items():
        for prompt, expected in questions[::step]:
            if category != "instructions":
                prompt += " Give only the number as an integer, fraction or decimal."
            else:
                prompt += " Output only the requested text."
            yield category, prompt, expected
    for prompt, name, value in TOOL_CASES[::step]:
        arg = TOOLS[name][1]
        yield "tools", prompt, [{"name": name, "arguments": {arg: value}}]
    for prompt in CONVERSATION:
        yield "conversation", prompt, None


def correct(category, answer, expected):
    if category in ("tools", "instructions"):
        return answer == expected
    try:
        return abs(Fraction(answer) - Fraction(str(expected))) <= Fraction(1, 1_000_000)
    except (ValueError, ZeroDivisionError):
        return False


def collect_reply(stream, monitor):
    text, calls = [], []
    with closing(stream):
        for chunk in stream:
            if monitor is not None:
                monitor.check()
            text.append(chunk.message.content or "")
            calls.extend(chunk.message.tool_calls or [])
            if chunk.done:
                chunk.message.content = "".join(text)
                chunk.message.tool_calls = calls
                return chunk
    raise ConnectionError("Study reply ended before Ollama finished.")


def evaluate(client, model, options, case, *, thinking=False, monitor=None):
    category, prompt, expected = case
    request = {"tools": SCHEMAS} if category == "tools" else {}
    uncapped = options.get("num_predict") == -1
    try:
        result = client.chat(
            stream=uncapped,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            think=thinking,
            options=options,
            **request,
        )
        if uncapped:
            result = collect_reply(result, monitor)
    except ResponseError as error:
        if category != "tools" or "does not support tools" not in str(error).lower():
            raise
        return {
            "category": category,
            "prompt": prompt,
            "expected": expected,
            "answer": None,
            "truncated": False,
            "passed": False,
            "tokens": None,
            "duration_ns": None,
            "error": str(error),
        }
    answer = (result.message.content or "").strip()
    if category == "tools":
        answer = [c.function.model_dump() for c in result.message.tool_calls or []]
    truncated = result.done_reason == "length"
    return {
        "category": category,
        "prompt": prompt,
        "expected": expected,
        "answer": answer,
        "truncated": truncated,
        "passed": None
        if expected is None
        else not truncated and correct(category, answer, expected),
        "tokens": result.eval_count,
        "duration_ns": result.eval_duration,
    }


def summarize(rows, models, *, custom=False):
    for model in models:
        results = [r for r in rows if r["model"] == model]
        scores = []
        for category in (*QUESTIONS, "tools"):
            checks = [r["passed"] for r in results if r["category"] == category]
            scores.append(f"{category} {sum(checks)}/{len(checks)}")
        print(
            f"\n{model}  {sum(r['passed'] is True for r in results)}/{sum(r['passed'] is not None for r in results)}"
        )
        print(" | ".join(scores))
        numeric = [
            r
            for r in results
            if r["category"] in QUESTIONS and r["category"] != "instructions"
        ]
        final_numbers = sum(
            correct(r["category"], r["answer"].splitlines()[-1].strip(), r["expected"])
            for r in numeric
            if r["answer"] and not r["truncated"]
        )
        print(
            f"Correct numeric final lines (explanations allowed): {final_numbers}/{len(numeric)}"
        )
        rates = [
            r["tokens"] * 1e9 / r["duration_ns"]
            for r in results
            if r["category"] == "conversation"
            and (r["tokens"] or 0) >= 64
            and r["duration_ns"]
        ]
        if rates:
            print(
                f"Long replies: {median(rates):.2f} tokens/s (median of {len(rates)})"
            )
        print(f"Truncated responses: {sum(r['truncated'] for r in results)}")

    # Match prompts by seed even when the heavy run reverses model order.
    def passed_trials(model):
        return {
            (r["seed"], r["prompt"])
            for r in rows
            if r["model"] == model and r["passed"]
        }

    baseline = passed_trials(models[0])
    for model in models[1:]:
        trials = passed_trials(model)
        wins = len(trials - baseline)
        losses = len(baseline - trials)
        left, right = (models[0], model) if custom else ("Q4", "Q6")
        print(
            f"Correct on the same trials: {right} only {wins} | {left} only {losses} | {right} net {wins - losses:+d}"
        )


def study_report(models, light, thinking, custom, uncapped=False):
    mode = "light" if light else "heavy"
    if custom or thinking or uncapped:
        key = sha256(json.dumps(models).encode()).hexdigest()[:12]
        variant = "think" if thinking else "chat"
        if uncapped:
            variant += "-uncapped"
        return REPORT.with_name(f"study-{mode}-{variant}-{key}.json")
    report = REPORT.with_name(f"qwen-study-{mode}.json")
    legacy = REPORT.with_name("qwen-study-portable.json") if light else REPORT
    return legacy if not report.exists() and legacy.exists() else report


def run_study(
    client, models, installed, options, *, light, thinking=False, custom=False
):
    uncapped = options.get("num_predict") == -1
    report = study_report(models, light, thinking, custom, uncapped)
    questions = list(cases(light=light))
    seeds = SEEDS[:1] if light else SEEDS
    print(
        f"{'Light' if light else 'Heavy'} study: {len(questions) * len(seeds)} requests per model"
    )
    settings = {
        "models": {name: installed[name].digest for name in models},
        "options": options,
        "seeds": list(seeds),
        "questions": [list(q) for q in questions],
        "tools": SCHEMAS,
    }
    if custom or thinking or uncapped:
        settings["thinking"] = thinking
        print(f"Thinking {'on' if thinking else 'off'} | Checkpoint: {report}")
    rows = []
    if report.exists():
        saved = json.loads(report.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            print(
                f"Settings or models changed. Rename {report} before starting a new run."
            )
            return 1
        rows = saved["results"]
    report.parent.mkdir(exist_ok=True)
    if len(rows) < len(models) * len(questions) * len(seeds):
        try:
            monitor = StudyMonitor(light=light)
            with monitor.track(report.with_name(f"{report.stem}-temperature.csv")):
                run_questions(client, models, settings, rows, monitor, report)
        except (ThermalStop, OSError, ValueError) as error:
            print(f"Study benchmark stopped: {error}. Rerun to resume.")
            return 1
    summarize(rows, models, custom=custom)
    print(f"Answers and conversation samples: {report}")
    return 0


def run_questions(client, models, settings, rows, monitor, report):
    questions = settings["questions"]
    options = settings["options"]
    seeds = settings["seeds"]
    first = True
    total = len(models) * len(questions) * len(seeds)
    for index, seed in enumerate(seeds):
        # Reverse order on the second pass to balance warm-up and temperature effects.
        for model in models if index % 2 == 0 else reversed(models):
            done = sum(r["model"] == model and r["seed"] == seed for r in rows)
            if done == len(questions):
                continue
            started = False
            try:
                for case in questions[done:]:
                    monitor.before_question(rest=not first)
                    first = False
                    started = True
                    print(
                        f"[{len(rows) + 1}/{total}] {model} seed {seed} {case[0]}",
                        flush=True,
                    )
                    row = evaluate(
                        client,
                        model,
                        {**options, "seed": seed},
                        case,
                        monitor=monitor,
                        thinking=settings.get("thinking", False),
                    )
                    rows.append({"model": model, "seed": seed, **row})
                    tmp = report.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps({"settings": settings, "results": rows}, indent=2),
                        encoding="utf-8",
                    )
                    tmp.replace(report)
                    monitor.check()
            finally:
                if started:
                    client.generate(model=model, keep_alive=0)
