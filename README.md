## Text chat

With Ollama running locally and `qwen3:4b-instruct` installed, run
`uv run python -m agent_assistant`. Type `/quit` to exit.

The CLI reads `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and
`OLLAMA_MODEL` (default `qwen3:4b-instruct`) from the environment. It contacts
Ollama on the first message. If a request fails or the reply is empty,
you can retry without adding the failed turn to the conversation.

Run the offline tests with `uv run python -m unittest discover -s tests -v`.

## Default voice — Piper JARVIS High

The assistant runs [JARVIS High](https://huggingface.co/vishalrao8/piper-jarvis-high)
locally. On a fresh checkout, download the model and matching config once
from the project root.

```bash
mkdir -p models/piper
base=https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/cfef54cd400ee23f06a7992decc1c597d8d007ae
for file in en_GB-jarvis-high.onnx en_GB-jarvis-high.onnx.json; do
    curl -fL "$base/$file" -o "models/piper/$file.part" && mv "models/piper/$file.part" "models/piper/$file"
done
```

The Python API loads the model on the first spoken turn and reuses it.
The model config supplies noise and pacing defaults. Playback includes
the author's low-pass filter, volume leveling and peak limiting.
To use another local Piper voice, set `TTS_VOICE` to its filename without
`.onnx`. Keep the matching `.onnx.json` beside the model.

## Optional Kokoro setup

From the project root, download the [Kokoro ONNX release files](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) once if missing.

```bash
mkdir -p models/kokoro
for file in kokoro-v1.0.onnx voices-v1.0.bin; do
    curl -fL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/$file" \
        -o "models/kokoro/$file.part" && mv "models/kokoro/$file.part" "models/kokoro/$file"
done
```

Test Lewis on the default output device without starting Whisper or Ollama.

```bash
TTS_ENGINE=kokoro uv run python -c 'from agent_assistant.speech_synthesizer import SpeechSynthesizer; SpeechSynthesizer().speak("Good evening. How can I help?")'
```

## Choose a voice

Run one command from the project root. Restart to change engines.

```bash
uv run python -m agent_assistant                       # Piper, JARVIS High
TTS_ENGINE=kokoro uv run python -m agent_assistant     # Kokoro, Lewis
```

Only the selected engine loads on the first spoken answer. It stays warm
until exit. Set `TTS_VOICE` to choose a voice and `TTS_SPEED` to adjust
its speed (0.5 to 2.0, default 1.0).

```bash
TTS_ENGINE=kokoro TTS_VOICE=bm_george TTS_SPEED=1.1 uv run python -m agent_assistant
```

## Optional hands-free input

Wake listening starts **off**. From the project root, run
`bash scripts/setup_wake.sh` once to download the openWakeWord and Silero
ONNX files into the ignored `models/wake/` directory.

- Type `/wake` and wait for the microphone ready message. Say **Hey Jarvis**,
  wait for the short tone or “Speak now”, then speak one request.
  If nothing triggers within six seconds, the console shows the microphone
  peak and best wake score once. A peak near zero while speaking suggests
  muted or misrouted input. A score of 0.5 or two consecutive scores of
  at least 0.3 trigger the wake phrase.
- Type `/wake 9` to switch wake detection and command capture to device 9,
  or `/wake 8` to switch back. Plain `/wake` reuses the last selection
  until exit. Manual push-to-talk always uses device 8.
- Recording ends after about 0.96 seconds of silence or 30 seconds total.
  If speech never starts, listening resumes after 4 seconds.
- The microphone closes during the reply. Say **Hey Jarvis** again for
  the next request. Detection runs locally without saving recordings.
- Type `/mute` to stop listening and discard any unfinished recording.
  An already submitted turn finishes normally.
- `/v` and `/voice` still work independently. They pause wake listening
  until the manual window closes, then restore its previous state.

## Push to talk

Type `/v` or `/voice` once. Hold the **Hold to talk** button or press and
hold **Space** in the window. Release to send. The window stays open.
Wait for **Hold to talk** to return before speaking again. Recording stays
off while Jarvis responds. Switching away during recording cancels that turn.
Esc or closing the window returns to text chat after any active reply finishes.
This requires a desktop and Tkinter. No global keyboard hooks are installed.

The microphone is device 8 at 48 kHz. Whisper transcribes locally after release.
Typed and spoken turns share one conversation. Only voice turns play audio.
Ollama streams voice responses. The selected engine reads completed sentences
in order while generation continues. If playback fails, the answer stays in
the chat. A network failure can interrupt
a spoken reply, but an incomplete turn is never added to history.
Use `/reset` to clear the conversation.

Voice and text share the Jarvis system prompt in `src/agent_assistant/config.py`.
Jarvis gives concise status updates and suggests next steps. It can guide
you through a task but cannot run commands or control devices. Restart the
assistant to load prompt changes. Jarvis defaults to a short paragraph. Ask for details or a specific format
when you need a longer answer. Playback skips emojis and extra whitespace
without changing the displayed reply or conversation history.
