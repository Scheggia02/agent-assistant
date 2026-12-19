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
ollama pull gemma4:31b
uv run scripts/setup_pocket.py
uv run python -m agent_assistant
```

The first launch may download Whisper. On later runs, just use the last
command. To use a different installed model, set `OLLAMA_MODEL` before launch.

## In the terminal

Press **Enter** to send, **Ctrl+J** for a new line, or **Enter** on an empty
prompt to skip audio. **Shift+Enter** also works in terminals that distinguish it.

| Command | What it does |
| --- | --- |
| `/tts on` - `/tts off` | Toggle spoken replies, including answers to typed prompts |
| `/v` | Open push-to-talk. Hold Space to speak and release to send |
| `/wake` - `/mute` | Start or stop listening for the wake phrase |
| `/persona` | Choose Jarvis, TARS or Iris |
| `/reset` - `/quit` | Clear the conversation or exit |
| `/help` | Prints out general info and other commands

Jarvis is the default. For hands-free use, run `bash scripts/setup_wake.sh`
once. TARS and Iris need the [Kokoro model and voices](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)
in `models/kokoro/`.

## Project map

- [src/agent_assistant/](src/agent_assistant/) — `main.py` handles the console,
  `application.py` coordinates voice and text, and `config.py` sets model defaults.
- [scripts/](scripts/) — Model setup, voice previews and benchmarks.
- [tests/](tests/) — Offline tests. Run `uv run python -m unittest discover -s tests`.

See the [roadmap](ROADMAP.md) for planned tools, memory and study sessions.
