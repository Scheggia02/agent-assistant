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
| `uv run python -m agent_assistant --overlay` | Floating overlay. Hold the mic to speak or click the keyboard to type. |
| `uv run python -m agent_assistant --gui` | Desktop chat with model and persona selectors, voice input, optional speech, Stop and New chat |

The Qt windows share one running session. Choose **Overlay** in chat or
**Open chat** in the overlay menu. Closing chat quits the session. Neither view
starts the microphone automatically.

- The chat header shows the model beside the assistant's name. Hover over a
  shortened model name to see it in full.
- A red dot on the mic means a request is being recorded. It disappears
  when the assistant returns to standby or starts processing the recording.
- Press Enter to send or Shift+Enter for another line. The input grows up to
  five lines. A warning above it indicates when the next message would drop
  older turns from the model's context. Those turns remain visible in chat.
- Once the complete answer appears in chat, type a follow-up and press Enter
  or click **Send** to cut off speech and keep the answer in history.
  Esc stops playback without sending your draft.
- **Settings** opens a separate window. Chat stays usable while you adjust
  the assistant, voice input and voice output. Press Esc in Settings to close it.
- Under **Voice input**, select a microphone by name and device number.
  Reopen Settings to refresh the list.
- Under **Voice output**, adjust **Volume** from 0% to 100% as a reply plays.
  This changes the assistant's speech only. The default is 100%. The microphone
  and volume choices are saved across restarts.
- In **Manual** chat mode, click the mic once to record and again to send.
  **Stop** or Esc discards a recording, cancels transcription or interrupts
  a reply. If your words are already visible when you cancel before the
  answer starts, chat marks the request as cancelled. A running search or
  model request may show **Stopping…** until it returns.
- In **Settings**, **Thinking** saves your preference across restarts. It is
  disabled for models without thinking support. **Info** shows the active
  model, its capabilities, configured context window, reply reserve and model
  maximum when available. Session usage estimates the system prompt and saved
  turns, excluding temporary tool results and the in-progress turn.
- **Live** listens without a wake phrase and sends after a pause. Wait for
  **Live · speak now** between replies. **Wake word** waits for the persona’s
  phrase. Click the active chat mic or select **Manual** to mute hands-free
  input. During recording or transcription, the mic, **Stop** and Esc all
  discard the request and switch back to Manual. Once the assistant is
  thinking or speaking, muting leaves the reply running. Use **Stop** or
  Esc to interrupt it.
  Run `bash scripts/setup_wake.sh` once before using these modes.

On Linux, enable **Global push-to-talk** in Settings or the overlay menu
for the current session. Approve the shortcut in the desktop dialog. The app
suggests Ctrl+Alt+Space and displays the assigned keys. Hold to record and
release to send, even in another application. If a release is lost, the app
discards the recording after 60 seconds. This option requires the XDG
GlobalShortcuts portal and Gio in the system Python (`/usr/bin/python3`).
The regular mic controls work independently.

In the compact overlay, click the keyboard beside the mic to type a message.
Press Shift+Enter for another line. Press Enter or click the arrow to send. Esc,
the down arrow or clicking outside collapses the editor and keeps your draft
for this session. The chat window has its own draft.

Drag the middle of the overlay to move it. Click there to discard a recording
or stop a reply. During Live or Wake recording or transcription, pressing
the overlay mic mutes and discards the request. Otherwise, hold it to talk.
Right-click or use the dots for wake, live, mute, persona and quit controls.
The expanded overlay shows a short preview of your question while thinking.
The overlay returns to compact mode as soon as speech ends. With speech off,
it shows up to three lines of the answer for eight seconds. Click the text
to open chat, hold the mic to speak or click the keyboard to reply immediately.
Opening the overlay, turning on Wake or Live, and using push-to-talk all
keep your **Speak replies** preference. Change it in Settings or with `/tts on`
or `/tts off` in the terminal.
On Wayland, window placement and stacking depend on the compositor.

Chat formats Markdown and equations as the assistant replies. Use
`\(x\)` or `$x$` for inline math and `\[x\]` or `$$x$$` for centered equations.
Equations render locally with ZiaMath. Code examples stay literal.
The overlay previews formulas as text without the surrounding math delimiters.
The terminal keeps the original LaTeX, including delimiters.
Press Ctrl+C to copy one equation or a passage containing several equations.
Equations paste as LaTeX without delimiters, with surrounding text and line breaks intact.

Development installs include PySide6 Essentials and ZiaMath. For a terminal-only install,
use `uv run --no-dev python -m agent_assistant`. For a desktop install without
development tools, use `uv run --no-dev --extra desktop python -m agent_assistant --gui`.
See the [interface walkthrough](docs/INTERFACES.md).

### Voice lab

Select a persona in **Settings**, then choose **Voice output → Open voice lab**.
The lab uses installed voices and runs locally. Hands-free listening pauses
while the lab is open and resumes when you close it.

- Choose a Pocket voice or mix up to three English Kokoro voices. The numbers
  are relative weights. For example, 2 and 3 give a 40% and 60% blend.
  The first voice determines American or British pronunciation.
- Adjust speed, effect and intensity. At 0% you hear the unprocessed voice.
- Enter a sample and click **Preview**. **Stop** interrupts playback.
  Previews use your reply volume and stay out of chat history.
- **Save** applies the voice to this persona across sessions. **Cancel**
  discards the draft. To restore the original voice, click **Reset** then **Save**.

| Persona | Approach | Default voice |
| --- | --- | --- |
| Jarvis | Anticipates practical next steps | Alba with Intercom |
| Iris | Follows the story and listens | Heart, Bella and Nicole |
| Metis | Weighs tradeoffs and recommends a course of action | Heart, Kore and Bella with Soft Focus |
| Aegis | Turns goals into concrete next steps | US Onyx and Fenrir with Command |

For Aegis, the three buttons at the top switch between American voice mixes
while preserving speed and effect settings.

### Advanced voice settings

Open **Settings → Voice input → Advanced voice settings**. Changes are saved
automatically and apply to the next hands-free request in chat or the overlay.
**Reset to defaults** restores only these four controls. Manual recording and
push-to-talk keep their own start and stop controls.

| Setting | Range | Default | Effect |
| --- | --- | --- | --- |
| Speech sensitivity | 0–100% | 50% | Increase if Wake or Live misses your speech. Lower it if background noise triggers recordings. |
| Wake word sensitivity | 0–100% | 50% | Increase if the assistant misses its wake phrase. Only affects Wake word mode. |
| Silence before sending | 0.4–4 s | 1.44 s | Increase if Wake or Live sends your question during a pause. |
| Wait for speech | 2–10 s | 4 s | Time to start speaking after the wake tone before the assistant goes back to waiting. |

Both timers move in 80 ms steps, matching the audio processing interval.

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

In Wake mode, say **Hey** followed by the selected assistant’s name, for
example **Hey Aegis**. Switching personas changes the wake phrase, voice
and effect together. Each [persona profile](src/agent_assistant/personas/)
defines its own voice settings. The local wake model converts the name to
tokens automatically.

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
Click an underlined source in chat to open it in your default browser.
Search itself only reads snippets. Ask for workspace changes separately.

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
