# Agent Assistant

[![CI](https://github.com/Scheggia02/agent-assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Scheggia02/agent-assistant/actions/workflows/ci.yml)

A local voice and text assistant for work and study. Paste a question into the
terminal, ask a follow-up out loud, and switch Ollama models without losing
the conversation.

## Quick start

Install Python 3.11, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download)
and curl. Start Ollama and check your installed models.

```sh
ollama list
```

Already have a local chat model? Use it. Otherwise, download one of your
choice with `ollama pull <name>`. The assistant never pulls an LLM for you.

From the repository root, install the default voice and start the assistant.

```sh
uv run scripts/setup_pocket.py
uv run python -m agent_assistant
```

Whisper may download its speech recognition model on first launch.
After setup, only the second command is needed.

## Choose an interface

| Command | Interface |
| --- | --- |
| `uv run python -m agent_assistant` | Terminal, including voice without opening a window |
| `uv run python -m agent_assistant --overlay` | Floating status pill. Hold the mic to speak and release to send. |
| `uv run python -m agent_assistant --gui` | Desktop chat with model and persona selectors, voice input, optional speech, Stop and New chat |

The Qt windows share one running session. Choose **Open overlay** in chat or
**Open chat** in the pill menu. Neither starts the microphone automatically.
Drag the middle of the pill to move it. Click there during a reply to stop it.
Right-click or use the dots for wake, live, mute, persona and quit controls.
On Wayland, window placement and stacking depend on the compositor.

Development installs include PySide6 Essentials. For a terminal-only install,
use `uv run --no-dev python -m agent_assistant`. For a desktop install without
development tools, use `uv run --no-dev --extra desktop python -m agent_assistant --gui`.
See the [interface walkthrough](docs/INTERFACES.md).

## Local tools

Type `/calc (12 + 8) * 3` for `(12 + 8) * 3 = 60` or `/time` for this
computer's date and time. These work in the CLI and desktop chat without an
LLM request. A compatible model can request either tool from spoken or typed
questions. The app displays the checked result directly. Automatic tool choice
and the expression depend on the model. Ask for one operation per turn.

The calculator accepts decimal numbers, parentheses, `+`, `-`, `*`, `/`,
`%` (remainder), and `^` or `**` for whole powers from −100 to 100. It limits
input to 256 characters and bounds depth and intermediate sizes. Rounded
decimal results use `≈`. Symbolic math and arbitrary code are unsupported.

## Choose a model

Use `/model` to list installed models and `/model <name>` to switch. Your
selection persists across restarts. Set `OLLAMA_MODEL` for a one-off override.

On first launch the app tries the [configured preference](src/agent_assistant/config.py)
if installed. Otherwise it can use a sole local chat model. If several models
are available, it asks you to choose. See [model selection](docs/MODELS.md)
for details.

## Talk or type

| Command | What it does |
| --- | --- |
| `/mic` | List microphones. Select one with `/mic <name or ID>`. |
| `/v`, `/voice`, `/talk` | Record in the terminal. Press Enter to send or Ctrl+C to cancel. |
| `/wake` | Listen for your persona’s wake phrase. |
| `/live` | Take turns speaking without a wake phrase. |
| `/mute` | Stop hands-free listening. |
| `/persona` | Choose a personality and voice. |
| `/help` | Show all commands. |

For wake and live modes, run `bash scripts/setup_wake.sh` once.
A rising pair means wake listening has started. A high tone means speak,
a lower tone means the recording was submitted, two low tones indicate an
error, and a falling pair confirms `/mute`. In `/live`, wait for the next
high tone after each reply.

## How it works

Whisper transcribes speech locally. Typed and spoken questions share one
conversation. Ollama streams replies to the active interface. Pocket TTS or
Kokoro can read them aloud. See the [architecture](docs/ARCHITECTURE.md).

## Performance

On a Radeon 880M, three tested models generated **23–28 tokens/s** on long
replies. This measures text generation only. [Results](docs/MODELS.md) ·
[Run the benchmarks](docs/BENCHMARKS.md)

## Development checks

To enable local checks, run this once per clone from the repository root.

```sh
git config --local core.hooksPath .githooks
```

Before a commit, Ruff checks the staged files for lint and formatting errors.
Before a branch push, Pyright and the offline tests check the outgoing commit.
A failed check stops the operation and leaves your edits intact.

GitHub [CI](https://github.com/Scheggia02/agent-assistant/actions/workflows/ci.yml)
runs on pushes to `main` and on pull requests. If a run fails, open the failed
step. The summary also shows the last 120 lines of a failed test run. Push a
fix to rerun CI, or retry the job if the failure was temporary.

To run the checks manually, use Python 3.11 from the repository root.

```sh
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pyright
uv run --locked python -m unittest discover -s tests
```

Run `uv run ruff format` to apply formatting. Pyright checks the application in
`src/`. Ruff also checks scripts and tests. See [AGENTS.md](AGENTS.md) for
the project's Python conventions.

[Roadmap](ROADMAP.md) · [Interfaces](docs/INTERFACES.md)
