## Text chat

With Ollama running locally and `bonsai-2:latest` installed, run
`uv run python -m agent_assistant`. Type `/quit` to exit.

The CLI reads `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and
`OLLAMA_MODEL` (default `bonsai-2:latest`) from the environment. It contacts
Ollama on the first message. If a request fails or the reply is empty,
you can retry without adding the failed turn to the conversation.

Each chat request keeps the model warm for up to five idle minutes.
On exit, the assistant asks Ollama to unload the model it used. This covers
quit commands, Ctrl+C, Ctrl+D, SIGHUP (Unix), SIGTERM and Python exceptions. Active
voice work can finish before cleanup. Closing only the manual window returns
to chat. The Ollama service and other models stay running. Another client
using the same model may need to reload it. After an abrupt kill or failed
cleanup, the model has a five-minute idle timeout from the last request.
Use `ollama ps` to check loaded models.

Run the offline tests with `uv run python -m unittest discover -s tests -v`.

## Application structure

- `__main__.py` prepares the hardware runtime before loading the console.
- `main.py` handles terminal input, command feedback and exit signals.
  `input_resolver.py` separates command aliases from their arguments.
- `application.py` owns one session. Typed prompts and local voice turns
  share a conversation, Ollama client and local speech output.
  Shutdown stops wake listening and waits for voice work before closing Ollama.
- `terminal.py` displays temporary status messages and streams replies.

## Windows 11 with an NVIDIA GPU

Install a current NVIDIA driver, [Ollama for Windows](https://ollama.com/download/windows)
and [uv](https://docs.astral.sh/uv/getting-started/installation/). Start Ollama.
Copy the project including `src/`, `scripts/`, `pyproject.toml`, `uv.lock`,
`.python-version` and the local `models/` directory. Leave the Linux
`.venv/` and `cache/` behind. The models are ignored by Git, so transfer
them separately if cloning. Include `models/wake` for hands-free use,
`models/kokoro` for Iris and TARS and `models/pocket` for Jarvis and the benchmark.

In PowerShell from the project root, run the following once.

```powershell
ollama pull bonsai-2:latest
uv run scripts/setup_pocket.py
```

Setup refreshes Pocket's local file paths even when the weights were copied.
The Windows x64 environment includes CUDA 12 runtime libraries, cuBLAS and
cuDNN. The NVIDIA packages alone take roughly 1.3 GB of downloads.
If a native module fails to load, check the x64 Visual C++ runtime.

Launch on either machine with `uv run python -m agent_assistant`.
Windows uses the default input device unless you specify a microphone number.
Whisper checks CTranslate2 for CUDA FP16 support independently of PyTorch.
Look for `CUDA float16` at startup and check for a fallback warning on the
first voice turn. To compare actual CPU and GPU transcription times using
Pocket Alba, run `uv run scripts/benchmark_whisper.py`.
After a chat request, run `ollama ps` in another terminal. Its PROCESSOR
column reports the LLM placement independently of Whisper.

CPU thread counts for Whisper and Ollama follow physical core count when
available. Pocket TTS stays on CPU with up to four threads. To force
CPU transcription in PowerShell, set `$env:WHISPER_ROCM = "0"` before
launching. Restore automatic selection with `Remove-Item Env:WHISPER_ROCM`.

## Spoken replies

Speech starts off. Use `/tts on` to hear answers to typed prompts, `/tts off`
to stop speech, or `/tts` to check the current setting. Opening push-to-talk
or starting wake listening turns speech on for the session. Closing the
window, muting the microphone or resetting chat leaves the setting unchanged.

Once the written answer finishes streaming, you can type while it plays.
Press **Enter** on an empty prompt to skip the remaining audio, or submit
your next message to stop playback and continue. Both keep the written
answer in history and leave speech enabled for the next turn.

## Audio settings

Edit the constants at the top of the relevant file in `src/agent_assistant/`
and restart. The terminal commands `/wake 7` and `/v 7` still override the
microphone for the current session.

| File | Settings |
| --- | --- |
| `audio_config.py` | Default microphones, input rate, shared 16 kHz speech rate, Whisper and Pocket CPU threads |
| `wake.py` | Wake sensitivity, silence duration, speech thresholds, timeout and cue tone |
| `speech_recognizer.py` | Whisper decoding and quiet-input retry |
| `speech_synthesizer.py` | Pocket playback and Kokoro pacing |
| `reply_playback.py` | Sentence lookahead and playback polling |
| `playback_reference.py` | Echo timing and correlation thresholds |
| `voice_effects.py` | Pocket filter chains, Android vocoder and Halo pitch layers |

## Personalities

Run `uv run python scripts/preview_voices.py` to hear both local voices.
Append `tars` or `iris` to hear just one. No microphone, Whisper or Ollama
is needed.

Type `/persona` in the terminal to see the choices. The star marks the
current one. Switch at any time during a terminal session.

| Command | Style | Local voice |
| --- | --- | --- |
| `/persona jarvis` | Composed, precise, dry British wit | Pocket TTS Alba, Intercom by default |
| `/persona tars` | Practical, candid, dry humor | Kokoro Michael at normal speed |
| `/persona iris` | Warm, playful, relaxed | 55% Heart, 30% Bella, 15% Nicole with variable pacing |

Switching interrupts a spoken reply and preserves the conversation. Both
voice modes and text use the new personality. Each profile lives in its own
file under `src/agent_assistant/personas/`. The active phrase switches with
the persona, including while listening. Say **Hey Jarvis**, **Hey TARS**
(pronounced “tars”), or **Hey Iris**. Switching preserves your mic and mute state.
Use `/reset` to clear history without changing personality.
Restarting restores Jarvis. TARS and Iris use Kokoro by default.
Each persona file groups voice settings, style and profile fields in that order.
Jarvis uses the existing `TTS_*` settings. TARS and Iris use `TARS_TTS_ENGINE`,
`TARS_TTS_VOICE`, `TARS_TTS_SPEED` and their `IRIS_TTS_*` equivalents.
Selecting an explicit Iris voice disables her default blend. For example,
after downloading Anna, run
`IRIS_TTS_ENGINE=pocket IRIS_TTS_VOICE=anna uv run python -m agent_assistant`
and select `/persona iris`. The wake phrase stays **Hey Iris**.

## Jarvis voice — Pocket TTS Alba

Run `uv run scripts/setup_pocket.py` once from the project root, then
`uv run python -m agent_assistant`. The setup script needs curl. It downloads
the English model, tokenizer and Alba into the ignored `models/pocket/`
directory. Rerun setup after moving the repository to refresh local paths.
Speech generation runs offline on the CPU. The model loads at startup. The wake phrase stays **Hey Jarvis**.

Use `uv run scripts/setup_pocket.py --list` for available voice names.
For example, download Charles with `uv run scripts/setup_pocket.py charles`
and launch with `TTS_VOICE=charles uv run python -m agent_assistant`.
Multiple names can be downloaded together. Existing files are reused.
Run `uv run scripts/preview_pocket.py` to render short WAVs for all installed
voices in `generated_audio/pocket/`. Append names to preview a subset,
for example `uv run scripts/preview_pocket.py anna jane`. Use `--text "Ready?"`
to change the line. This replaces each selected voice's previous preview.
See [voice origins and licenses](https://huggingface.co/kyutai/tts-voices).

Type `/effect` in chat to list filters. Use `/effect D` for Android or
`/effect A` to return to natural speech. Changes apply to the next Pocket
sentence and last until exit. Kokoro ignores these effects.
Set defaults in `src/agent_assistant/personas/jarvis.py` or use environment
variables, for example `TTS_EFFECT=D uv run python -m agent_assistant`.
Keep `TTS_SPEED=1` for the fastest processing without time stretching.

### Filter settings

Edit `src/agent_assistant/voice_effects.py` and restart to customize.
Delay mix and feedback are fractions. Pitch shifts are in semitones.
B and D share an 82 Hz high-pass filter and a compressor with a −19 dB
threshold, 2.2 ratio, 14 ms attack and 100 ms release.

| Preset | Settings |
| --- | --- |
| A Original | Bypass all effects |
| B Deep | −4 semitones, shared compressor chain, +3 dB low shelf at 400 Hz |
| C Intercom | 630 Hz high-pass, 1550 Hz peak +8 dB Q 1.6, 19 dB distortion, 2900 Hz low-pass, 500 Hz high-pass, 55 ms delay with 14% feedback and 18% mix |
| D Android | 20 bands from 105 to 8200 Hz, carriers at 134 and 201 Hz with 47 harmonics and 0.6 falloff exponent, 38 Hz envelope smoothing, 0.18 original + 0.82 vocoder + 0.65 consonants above 4400 Hz, shared compressor chain, 9 ms delay with 36% feedback and 25% mix |
| E Halo | Gains of 0.84 at +2.5 semitones, 0.52 at +7 and 0.18 original. Chorus 0.54 Hz, depth 0.34, centre 19 ms, mix 38%. Delay 200 ms, feedback 26%, mix 25%. Reverb room 0.72, damping 0.62, wet 0.35, dry 0.96 |

## Kokoro voices for TARS and Iris

From the project root, download the [Kokoro ONNX release files](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) once if missing.

```bash
mkdir -p models/kokoro
for file in kokoro-v1.0.onnx voices-v1.0.bin; do
    curl -fL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/$file" \
        -o "models/kokoro/$file.part" && mv "models/kokoro/$file.part" "models/kokoro/$file"
done
```

Run `uv run scripts/preview_voices.py` to hear both voices. The selected
engine loads at startup and stays warm until you switch engines or exit.
To use Kokoro for Jarvis too, run
`TTS_ENGINE=kokoro TTS_VOICE=bm_george TTS_SPEED=1.1 uv run python -m agent_assistant`.

## Optional hands-free input

Wake listening starts **off**. From the project root, run
`bash scripts/setup_wake.sh` once to download the local sherpa-onnx keyword model
and Silero voice activity model into the ignored `models/wake/` directory.

- Type `/wake` and wait for the microphone ready message. Say the active wake phrase,
  wait for the short tone or “Speak now”, then speak one request.
  If nothing triggers within six seconds, the console shows the microphone
  peak once. A peak near zero while speaking suggests muted or misrouted input.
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
  the raw mic peak every two seconds of playback.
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

Push-to-talk defaults to device 7 on Linux and the default microphone on Windows at 48 kHz. Use `/v 8` or `/voice 8` to
choose another microphone. The window title shows the selected device.
The selection lasts until exit and does not change wake listening.
Whisper transcribes locally after release. If the speech filter rejects
the whole recording despite sustained input, the app retries once with
increased gain and the speech filter still enabled.
Typed and spoken turns share one conversation and the same `/tts` setting.
In an interactive terminal, gray `Transcribing...` and `Agent is thinking...`
messages disappear as each wait ends. Both typed and spoken replies print
as Ollama delivers text. Redirected output skips the wait messages.
For long conversations, the app keeps the system prompt and current question,
then includes the newest complete turns that fit. It estimates token counts
and reserves about 2048 of the 16384 tokens for the reply. Older exchanges
drop out after a successful turn. A single very large question or reply can
still reach the context limit.

Pocket TTS uses its own tokenizer to split long sentences at clause or word
boundaries before playback. Each part fits its 50-token limit and can play
while the next part renders.
While Ollama continues streaming text, the speech engine prepares one
sentence ahead. One output stream plays the whole reply with no added
pause between sentences. If the next sentence is late, the stream waits
with silence. Interrupting stops playback and discards buffered speech.
A sentence already being synthesized can finish rendering silently.
If playback fails, the answer stays in the chat. An incomplete turn after
a network failure is never added to history.
Use `/reset` to clear the conversation.

## Tune replies

Voice and text share three settings. Restart the app after editing them.

- `SHARED_PROMPT` in `src/agent_assistant/config.py` guides every persona.
  Casual conversation is the default. Ask for advice, a lesson or a quiz
  in plain language. Change the subject to move on. No mode switch is needed.
- `STYLE` in each file under `src/agent_assistant/personas/` controls character
  and tone. Switching personas keeps the current model and chat history.
- `OLLAMA_OPTIONS` and `OLLAMA_THINK` in `config.py` set common generation
  defaults. `MODEL_OVERRIDES` sets Bonsai temperature to 0.95. Unlisted models
  keep their own temperature. The vanilla benchmark uses independent settings.

Playback ignores Markdown asterisks and emojis, but reads common
arithmetic aloud. For example, `3 * 4 / 2^2` becomes “3 times 4 divided by 2
to the power of 2.” This handles simple expressions, not arbitrary LaTeX.
Displayed replies and conversation history keep their original formatting.

## Compare local models

With Ollama running, run `uv run scripts/benchmark_models.py` from the project
root. It compares installed copies of `gemma4:e4b`, `bonsai-2:latest` and
`qwen3.5:9b` with identical prompts, no app persona or system message, and
thinking disabled. Each model warms up once and unloads after its tests.

The table reports four exact-answer checks plus one simulated tool call,
median time to first text, median time to the first sentence on conversational
prompts, and median tokens per second. These timings exclude speech synthesis.
Review the actual replies in `cache/model-benchmark.json` for conversation quality.

## Fedora Radeon 880M setup

On the Ryzen AI 9 365 laptop, close the assistant and wait for `ollama ps`
to be empty. Run `bash scripts/setup_radeon.sh` once. It uses sudo to add
a systemd drop-in for integrated GPU detection, Flash Attention and Q8 KV
cache for all local Ollama models. A separate tmpfiles rule disables CPU
boost system-wide now and on boot. The script restarts Ollama, checks
Bonsai with a short request, writes `cache/radeon-setup.log` and unloads it.

The assistant uses automatic GPU placement, 16384 context tokens and one
thread per physical core (10 on this laptop). Check for 100% GPU in the
log. Run `bash scripts/setup_radeon.sh --check` to preview the settings.
Use `bash scripts/setup_radeon.sh --undo` with Ollama idle to remove the
two files, enable boost and restart Ollama. The Windows setup is unchanged.

## Compare GPU settings on the Radeon laptop

Close the assistant and wait until `ollama ps` is empty. Run
`uv run scripts/benchmark_gpu.py --service-user` from the project root.
The flag uses sudo to start each temporary loopback server as the Linux
`ollama` account so it can read its own models. Omit the flag if your user
owns the model store. The system service configuration stays unchanged.

Each run warms up Bonsai, then streams the same three prompts at temperature
zero with 4096 tokens of context and thinking off. A uses automatic placement
with Flash Attention off and F16 cache. B enables Flash Attention. C also
uses Q8 cache. D uses A's settings with 24 layers requested on the GPU.
Check the actual placement, attention and cache in `cache/gpu-benchmark.json`
before comparing medians. A warning means the run needs review. Memory figures
come from Ollama after generation. The GPU figure is part of the total model
allocation. These figures exclude other programs and do not measure peak usage.

To compare hybrid splits with Flash Attention and Q8 enabled throughout, run
`uv run scripts/benchmark_gpu.py --service-user --hybrid`. This repeats C as
the full-GPU reference, then requests 30, 28, 24 and 20 GPU layers (E–H).
The benchmark checks the exact offload count in the server logs and writes
`cache/hybrid-benchmark.json` separately, preserving the original comparison.

### Temperature checks

Run `uv run scripts/benchmark_gpu.py --service-user --thermal` to compare
full GPU and 30 GPU layers with Flash Attention and Q8, first using four
Ollama CPU threads and then the physical core count. The results go to
`cache/thermal-benchmark.json` after each trial. The app settings stay unchanged.

All three GPU benchmark modes require Linux k10temp Tctl and amdgpu edge
sensors. Before each warmup, the benchmark waits up to three minutes for
five seconds at or below 65°C CPU and 60°C GPU. It samples every 0.2 seconds
during warmup and inference. A CPU reading of 90°C or higher, a sensor
failure or a cooldown timeout stops the series. The cutoff is a software
stop request, so temperatures can overshoot. Compare average and peak
temperatures alongside median time to the first sentence and tokens per
second. Discard aborted trials when comparing speed.

## Whisper Large-v3-turbo

Both voice modes and the benchmark use Large-v3-turbo with English transcription.
The app looks for the faster-whisper model in
`models/whisper/large-v3-turbo/` first, then uses the Hugging Face cache.
On a fresh checkout, before offline ROCm use, download the model once with
`uv run python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo')"`.
Model weights are excluded from Git.

## Radeon speech recognition with CPU fallback

`uv run python -m agent_assistant` on Linux checks CUDA first, then tries the locally installed ROCm build
for Whisper Large-v3-turbo. It probes GPU and FP16 support before starting.
If setup is missing or the probe fails or times out, the normal CPU build
runs with INT8 and a CPU-dependent thread count. Automatic startup never downloads ROCm.
A recoverable GPU model or transcription failure switches Whisper to CPU
for the rest of the session and retries the current recording once.
This applies to both voice modes and leaves Ollama's device selection alone.

Run `bash scripts/rocm.sh test` from the project root. It synthesizes one
short English question with Pocket Alba and measures the same 16 kHz audio on
Whisper Large-v3-turbo with CPU INT8 and ROCm FP16. Each backend gets one warm-up
and three timed runs. Compare median times and check the printed transcripts.
No microphone input or audio files are needed beyond the existing voice model.

This launcher targets this Linux x86-64 setup with the project Python 3.11
virtual environment, cached Whisper model, Pocket Alba, Ollama's ROCm 7.2.1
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
