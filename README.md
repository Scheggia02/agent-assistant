## Text chat

With Ollama running locally and `qwen3:4b-instruct` installed, run
`uv run python -m agent_assistant`. Type `/quit` to exit.

The CLI reads `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and
`OLLAMA_MODEL` (default `qwen3:4b-instruct`) from the environment. It contacts
Ollama on the first message. If a request fails or the reply is empty,
you can retry without adding the failed turn to the conversation.

On exit, the assistant asks Ollama to unload the model it used. This covers
quit commands, Ctrl+C, Ctrl+D, SIGHUP, SIGTERM and Python exceptions. Active
voice work can finish before cleanup. Closing only the manual window returns
to chat. The Ollama service and other models stay running. Another client
using the same model may need to reload it. After an abrupt kill or failed
cleanup, the model has a one-minute idle timeout from the last request.
Use `ollama ps` to check loaded models.

Run the offline tests with `uv run python -m unittest discover -s tests -v`.

## Personalities

Run `uv run python scripts/preview_voices.py` to hear both local voices.
Append `tars` or `iris` to hear just one. No microphone, Whisper or Ollama
is needed. The previous `/persona tars mix` and `/persona iris mix` commands
also select the corresponding current preset.

Type `/persona` in the terminal to see the choices. The star marks the
current one. Switch at any time during a terminal session.

| Command | Style | Local voice |
| --- | --- | --- |
| `/persona jarvis` | Composed, precise, dry British wit | Your startup TTS settings, normally Piper JARVIS High |
| `/persona tars` | Practical, candid, dry humor | Kokoro Michael at normal speed |
| `/persona iris` | Warm, playful, relaxed | 55% Heart, 30% Bella, 15% Nicole with variable pacing |

Switching interrupts a spoken reply and preserves the conversation. Both
voice modes and text use the new personality. Each profile lives in its own
file under `src/agent_assistant/personas/`. The active phrase switches with
the persona, including while listening. Say **Hey Jarvis**, **Hey TARS**
(pronounced “tars”), or **Hey Iris**. Switching preserves your mic and mute state.
Use `/reset` to clear history without changing personality.
Restarting restores Jarvis. TARS and Iris need the Kokoro files below.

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

Run one command from the project root to set the Jarvis voice.

```bash
uv run python -m agent_assistant                       # Piper, JARVIS High
TTS_ENGINE=kokoro uv run python -m agent_assistant     # Kokoro, Lewis
```

The selected engine loads on the first spoken answer and stays warm
until you change engines or exit. Set `TTS_VOICE` to choose a voice and `TTS_SPEED` to adjust
its speed (0.5 to 2.0, default 1.0).

```bash
TTS_ENGINE=kokoro TTS_VOICE=bm_george TTS_SPEED=1.1 uv run python -m agent_assistant
```

## Optional hands-free input

Wake listening starts **off**. From the project root, run
`bash scripts/setup_wake.sh` once to download the local sherpa-onnx keyword model,
openWakeWord and Silero files into the ignored `models/wake/` directory.

- Type `/wake` and wait for the microphone ready message. Say the active wake phrase,
  wait for the short tone or “Speak now”, then speak one request.
  If nothing triggers within six seconds, the console shows the microphone
  peak and best wake score once. A peak near zero while speaking suggests
  muted or misrouted input. The keyword detector reports 1 for a match and
  0 otherwise. Older installations without the keyword model can still
  use Jarvis through openWakeWord. Run the setup script for all three names.
- Type `/wake 9` to switch wake detection and command capture to device 9,
  or `/wake 8` to switch back. Plain `/wake` reuses the last selection
  until exit. Push-to-talk has a separate microphone selection.
- Recording ends after 1.44 seconds of detected silence. After the first
  speech score of 0.5, quieter speech scoring at least 0.25 also resets
  the timer. At 60 seconds without a full pause, the request is cancelled
  to avoid sending a partial command. Use `/v` for longer dictation.
  If speech never starts, listening resumes after 4 seconds.
- While wake mode is enabled, the microphone listens locally for the active phrase
  even during a reply. Say it again to cut off speech and discard queued
  sentences. Wait for the tone or “Speak now” before your next request.
  The detector uses a temporary copy of the outgoing speech to reduce
  speaker echo. It leaves the command recording unchanged. Audio is not saved.
  If interruptions fail, start with `WAKE_DEBUG=1 uv run python -m agent_assistant`
  and use `/wake 7` (or your chosen mic). During replies the console reports
  the raw mic peak and best filtered wake score every two seconds of playback.
  Headphones can help in rooms with strong reflections.
- Type `/mute` to stop listening and discard any unfinished recording.
  An already submitted turn finishes normally.
- `/v` and `/voice` still work independently. They pause wake listening
  until the manual window closes, then restore its previous state.

## Push to talk

Type `/v` or `/voice` once. Hold the **Hold to talk** button or press and
hold **Space** in the window. Release to send. The window stays open.
Press the button or Space during a reply to stop playback and record a new
request immediately. Release to send. Switching away during recording cancels
that recording. Esc or closing the window interrupts the reply and returns
to text chat. Opening the window also interrupts a wake-mode reply.
This requires a desktop and Tkinter. No global keyboard hooks are installed.

Push-to-talk defaults to device 7 at 48 kHz. Use `/v 8` or `/voice 8` to
choose another microphone. The window title shows the selected device.
The selection lasts until exit and does not change wake listening.
Whisper transcribes locally after release. If the speech filter rejects
the whole recording despite sustained input, the app retries once with
increased gain and the speech filter still enabled.
Typed and spoken turns share one conversation. Only voice turns play audio.
Ollama streams voice responses. The selected engine reads completed sentences
in order while generation continues. If playback fails, the answer stays in
the chat. A network failure can interrupt
a spoken reply, but an incomplete turn is never added to history.
Use `/reset` to clear the conversation.

Voice and text share the selected system prompt in `src/agent_assistant/config.py`.
Jarvis gives concise status updates and suggests next steps. It can guide
you through a task but cannot run commands or control devices. Restart the
assistant to load prompt changes. Jarvis defaults to a short paragraph. Ask for details or a specific format
when you need a longer answer. Playback skips asterisks, emojis and extra whitespace
without changing the displayed reply or conversation history.

## Whisper Large-v3-turbo

Both voice modes default to Large-v3-turbo with English transcription.
Run `uv run python -m agent_assistant` normally. Use
`WHISPER_MODEL=medium.en uv run python -m agent_assistant` to switch back
for a session. The benchmark uses the same model selection.

The app looks for the faster-whisper model in
`models/whisper/large-v3-turbo/` first, then uses the Hugging Face cache.
On a fresh checkout, before offline ROCm use, download the model once with
`uv run python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo')"`.
Model weights are excluded from Git.

## Radeon speech recognition with CPU fallback

`uv run python -m agent_assistant` prefers the locally installed ROCm build
for Whisper Large-v3-turbo. It probes GPU and FP16 support before starting.
If setup is missing or the probe fails or times out, the normal CPU build
runs with INT8 and ten threads. Automatic startup never downloads ROCm.
A recoverable GPU model or transcription failure switches Whisper to CPU
for the rest of the session and retries the current recording once.
This applies to both voice modes and leaves Ollama's device selection alone.

Run `bash scripts/rocm.sh test` from the project root. It synthesizes one
short English question with Piper and measures the same 16 kHz audio on
the selected Whisper model with CPU INT8 and ROCm FP16. Each backend gets one warm-up
and three timed runs. Compare median times and check the printed transcripts.
No microphone input or audio files are needed beyond the existing voice model.

This launcher targets this Linux x86-64 setup with the project Python 3.11
virtual environment, cached Whisper model, JARVIS High, Ollama's ROCm 7.2.1
libraries in `/usr/local/lib/ollama/rocm_v7_2`, and access to `/dev/kfd`
and a DRM render node. The first GPU check downloads checksum-pinned
CTranslate2 4.9.3 HIP and AMD runtime libraries into ignored `cache/rocm/`.
It uses curl, unzip, ar and tar with xz support. No system installation or
change to the project's locked dependencies is required.

- `bash scripts/rocm.sh check` checks GPU availability and FP16 support.
- `bash scripts/rocm.sh run` starts the assistant with GPU transcription.
- `WHISPER_ROCM=0 uv run python -m agent_assistant` forces CPU transcription.

The HIP build uses the CTranslate2 device name `cuda`. The benchmark fails
if the GPU is unavailable instead of reporting a CPU timing as a GPU result.
