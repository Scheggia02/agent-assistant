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

Start a text session from the repository root.

```sh
uv run python -m agent_assistant
```

For spoken replies with the default voice, run `uv run scripts/setup_pocket.py`
once. Whisper may download its weights the first time you send a recording.
The first transcription and spoken reply can take longer while the models
load. Both stay available for subsequent turns.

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
The expanded pill shows a short preview of your question while thinking.
While the assistant responds, it previews the reply. Click a finished
preview to open chat.
The pill expands automatically during a turn and shrinks when idle.
Opening the overlay enables speech for the session
and leaves the saved chat speech preference unchanged.
On Wayland, window placement and stacking depend on the compositor.

Development installs include PySide6 Essentials. For a terminal-only install,
use `uv run --no-dev python -m agent_assistant`. For a desktop install without
development tools, use `uv run --no-dev --extra desktop python -m agent_assistant --gui`.
See the [interface walkthrough](docs/INTERFACES.md).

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
| `/tts on`, `/tts off` | Enable or disable speech. Enter at an empty prompt skips playback. |
| `/persona` | Choose a personality and voice. |
| `/help` | Show all commands. |

For wake and live modes, run `bash scripts/setup_wake.sh` once.
A rising pair means wake listening has started. A high tone means speak,
a lower tone means the recording was submitted, two low tones indicate an
error, and a falling pair confirms `/mute`. In `/live`, wait for the next
high tone after each reply.

## Local tools

Use `/tools` in the terminal to list tools. Simple English time and date questions
use the Europe/Rome clock directly. Other tools need a compatible Ollama model.

Create `.workspace/` in the repository before using file tools. The terminal,
chat and overlay show tool activity. Replacing, moving, renaming or deleting
a file requires your approval.

- In chat or the overlay, review the paths and any replacement text, then
  click **Approve** or **Reject**. The overlay stays expanded while you decide.
  You can switch views without losing the request.
- In the terminal, type the displayed `/confirm <code>` or `/cancel`.
- Voice cannot approve changes. Hands-free requests pause while you decide.
  A new message or chat reset discards the pending action.

Compare first-turn tool selection with and without clock routing using installed
models. The benchmark scores tool names only and never executes actions.

```sh
uv run python scripts/benchmark_tools.py qwen3.5:4b qwen3.5:9b
```

## Web search

Ask a tool-capable local model “Search the web for the latest AMD processor
announcements.” No account or API key is required.

Web search is enabled by default. For current information, your local model
can send a search query to Yahoo through DDGS. The query may include
details from your conversation. To disable web search, launch with the
following setting.

```sh
WEB_SEARCH_ENABLED=0 uv run python -m agent_assistant
```

Each turn includes the current date in Europe/Rome. For questions about the
latest information, the assistant strips standalone years added by the model
unless you included a year in your question.

The assistant shows each query and retrieves up to ten snippets per query. **Raw**
counts matches returned by DDGS. **Accepted** counts those with a usable
web link and a nonempty snippet, before duplicate links are removed.
Zero raw results can also mean DDGS could not parse the provider's page.
Timeouts and rate limits are reported separately when DDGS identifies them.

The model can refine its query up to ten rounds total. Repeated queries
count toward the limit without contacting Yahoo again. The terminal and chat
show source links separately. Open chat from the overlay to review them.
Search never opens the linked pages. Ask for workspace changes separately.

To tune search, edit `SEARCH_BACKEND`, `SEARCH_MAX_RESULTS`, `SEARCH_MAX_ROUNDS`
or `SEARCH_TIMEOUT` (seconds per request) in [config.py](src/agent_assistant/config.py).

## How it works

Startup checks which local Ollama models can answer. A question starts
generation. Typed and spoken questions share one conversation, and each
interface can display replies as they stream. See [when each model runs](docs/ARCHITECTURE.md)
and [follow a request through the code](docs/INTERFACES.md#follow-a-request-through-the-code).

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
