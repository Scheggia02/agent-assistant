# Agent Assistant

A local AI assistant for work and study. Paste a tricky bit of code into the
terminal, ask a follow-up out loud, then interrupt the answer when it clicks.
Voice and text share one conversation.

Ollama runs the language model, Whisper transcribes English speech, and Pocket
TTS or Kokoro reads replies aloud and everything runs locally.

## Quick start

Install [Ollama](https://ollama.com/download), [uv](https://docs.astral.sh/uv/)
and curl. Start Ollama, then run these commands from the project root.

```sh
ollama pull qwen3.5:9b
uv run scripts/setup_pocket.py
uv run python -m agent_assistant
```

The first launch may download Whisper. On later runs, just use the last
command. To use a different installed model, set `OLLAMA_MODEL` before launch.
For example, run `OLLAMA_MODEL=gemma4:12b uv run python -m agent_assistant` on Linux.
If Ollama sends no data for 120 seconds, the request times out. Use `/model` to
choose a smaller installed model and retry. Active streams can run longer.

## In the terminal

Press **Enter** to send, **Ctrl+J** for a new line, or **Enter** on an empty
prompt to skip audio. **Shift+Enter** also works in terminals that distinguish it.

| Command | What it does |
| --- | --- |
| `/think on` - `/think off` | Toggle reasoning. Qwen 3.5 4B and 9B use 8K context in both modes |
| `/tts on` - `/tts off` | Toggle spoken replies, including answers to typed prompts |
| `/v` | Open push-to-talk. Hold Space to speak and release to send |
| `/wake` - `/mute` | Start or stop listening for the wake phrase |
| `/model` | List installed Ollama models. The active model has a star |
| `/model gemma4:e4b` | Switch for this session, keeping chat history and persona. The model loads on the next prompt |
| `/persona` | Choose Jarvis, TARS or Iris |
| `/reset` - `/quit` | Clear the conversation or exit |
| `/help` | Prints out general info and other commands

Jarvis is the default. For hands-free use, run `bash scripts/setup_wake.sh`
once. TARS and Iris need the [Kokoro model and voices](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)
in `models/kokoro/`.

## Compare Qwen 3.5 9B Q4 and Q6_K

Close the assistant to free memory. Skip the pull if you already have Q6_K.
Run the comparison against a running Ollama server from the project root.

```sh
ollama pull hf.co/unsloth/Qwen3.5-9B-GGUF:Q6_K
uv run python scripts/benchmark_models.py --qwen chat
```

Use `--qwen think` to compare reasoning. The script reuses a verified Q4 default
or prints the missing pull command. It unloads each model before testing the next.
Both models receive identical prompts and a fixed seed, without a persona.
The benchmark uses [Qwen's general sampling settings](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices)
and caps generation at 192 tokens in chat or 2,048 in thinking mode for a short local test.
Review timing, checks and raw answers in `cache/qwen-chat.json` or `cache/qwen-think.json`.
To try Q6_K interactively use `/model hf.co/unsloth/Qwen3.5-9B-GGUF:Q6_K`.

### Study accuracy

Close the assistant and choose one Q4 vs Q6 comparison.

| Mode | Command | Scored per model | Conversations per model | Total requests |
| --- | --- | ---: | ---: | ---: |
| Light | `uv run python scripts/benchmark_models.py --qwen study-light` | 35 | 3 | 76 |
| Heavy | `uv run python scripts/benchmark_models.py --qwen study-heavy` | 140 | 6 | 292 |

Light takes every other question in each category with one seed. Heavy
uses all questions twice, reversing model order on the second seed. Both use
chat mode without a persona and test calculus, discrete math, architecture,
statistics, reasoning, instruction following and simulated tool calls.

The summary counts trials only Q6 or only Q4 passed. Treat small differences
in the light run as inconclusive. The comparison includes model template differences.
Numeric answers allow an error of 0.000001. Extra text on numeric questions
and truncated answers fail. Read the unscored conversations in the report.
Only replies to conversation prompts with at least 64 generated tokens count
toward median generation speed.

Light saves to `cache/qwen-study-light.json`. Heavy saves to
`cache/qwen-study-heavy.json`. Existing checkpoints resume under their original
filenames. Each answer is saved. Press Ctrl+C and repeat the same
command to resume. Rename the report to start fresh on a different machine.

Light rests five seconds between requests, pauses at 72°C and stops at 85°C.
Heavy uses two seconds, 80°C and 90°C. With Ryzen Tctl available, both log
temperatures every 0.2 seconds to a matching `*-temperature.csv` file and
resume at 65°C. Sensor loss or a three-minute cooldown timeout stops the run.
An active request can finish before stopping, so temperatures can exceed these
thresholds. Without Tctl, only the fixed rests apply.

### Study any installed model

Use `--study light` or `--study heavy` with one or more tags from `ollama list`.
Start with a single thinking run on the same 38 prompts as the light comparison.

```bash
uv run python scripts/benchmark_models.py --study light --models qwen3.5:9b --think
```

Compare additional packages in chat mode with the first tag as the baseline.

```bash
uv run python scripts/benchmark_models.py --study light --models hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q6_K_XL gemma4:12b-it-qat
```

Add `--uncapped` to remove the study output limit in chat or thinking mode.
The context stays at 8,192 tokens. Uncapped runs use separate checkpoints
and check the thermal cutoff on each streamed chunk. Long replies can take
considerably longer. The strict score still requires the requested format.
A separate count accepts a correct number alone on the last line after an explanation.

The benchmark applies the same Qwen sampling preset to all tags in a run.
Chat uses 192 output tokens. `--think` switches to the thinking preset and
allows 2,048 tokens including reasoning, so replies can take longer. Both use
8,192 context tokens. Only final answers and tool calls are scored. Generation
rates include reasoning tokens. Models that explicitly reject tools fail those
questions. Use `--think` only with models that support it.

Each mode, ordered tag list and thinking setting has its own checkpoint.
Repeat the same command to resume. The original `--qwen study-light` and
`--qwen study-heavy` commands still verify Q4 and Q6 and accept `--think`.

## Project map

- [src/agent_assistant/](src/agent_assistant/) — `main.py` handles the console,
  `application.py` coordinates voice and text, and `config.py` sets model defaults.
- [scripts/](scripts/) — Model setup, voice previews and benchmarks.
- [tests/](tests/) — Offline tests. Run `uv run python -m unittest discover -s tests`.

See the [roadmap](ROADMAP.md) for planned tools, memory and study sessions.
