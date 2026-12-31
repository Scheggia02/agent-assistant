# Streaming speech roadmap

Start speaking sooner, keep natural pauses and let the user interrupt immediately.
Keep synthesis local. Text should continue streaming even when speech is slow or skipped.

## What works today

[SpeechStream](../src/agent_assistant/llm/reply.py) queues sentences while Ollama
generates text. [ReplyPlayback](../src/agent_assistant/audio/playback.py) keeps one
output stream open and lets the speech worker prepare one audio item ahead.
Playback can still run out of samples while the next sentence is being synthesized.

The first reply also waits for the voice model to load. Pocket currently collects
all the audio for a text segment before applying speed and effects. Kokoro returns
the whole sentence.

## Baseline

Local test sentence — “The easiest way to understand this is to look at a simple example.”

| Default voice | Model load | Warm synthesis | Audio duration |
| --- | ---: | ---: | ---: |
| Jarvis · Pocket | 4.70 s | 1.84 s | 2.92 s |
| Iris · Kokoro | 1.10 s | 1.45 s | 4.27 s |

Load times are single measurements. Warm timings are medians of three runs without
Ollama or device playback. In a separate test, Pocket yielded its first raw samples
after about 100 ms. Speed processing, effects and device latency still follow.

## Implementation order

- [ ] **1. Measure the full path.** Record request start, first model token, first
  speakable segment, first synthesized samples and first audio sent to the device.
  Count how often playback runs out of samples mid-reply and for how long. Exclude
  intentional pauses. Compare cold and warm runs with Ollama generating text.
- [ ] **2. Preload the selected voice.** Use the existing speech worker when speech
  is enabled. Keep startup responsive and reuse the loaded model across replies.
- [ ] **3. Split text at natural breaks.** Add `speech/segmenter.py`. Prefer a short
  opening clause, then longer sentences. Protect abbreviations, decimals, code
  and unfinished equations. Flush the last phrase on completion and discard it on Stop.
- [ ] **4. Stream Pocket audio.** Give [SpeechSynthesizer](../src/agent_assistant/speech/synthesizer.py)
  a common `stream(text, stop)` iterator yielding `(samples, rate)`. Start with
  [Pocket](../src/agent_assistant/speech/pocket.py) using `generate_audio_stream`.
  Pass the stop event through. Keep one synthesis worker and the existing audio callback.
- [ ] **5. Preserve voice quality.** Carry speed and [effect](../src/agent_assistant/speech/effects.py)
  state across chunks. Flush tails and fade once at the end. Listen for clicks,
  pitch changes and gaps, especially with Jarvis's Intercom effect.
- [ ] **6. Buffer by duration.** Track unplayed samples divided by sample rate,
  including the remainder of the current chunk. Start by testing 150–250 ms of
  initial audio, 1–2 s ahead and a 3 s cap. Play short completed replies immediately.
  Keep the audio callback free of synthesis, resampling and waits.
- [ ] **7. Evaluate Kokoro.** Compare `create_stream` phoneme batches with the
  current sentence path. Adopt it only if it improves latency without hurting
  pronunciation, blends or cancellation.
- [ ] **8. Verify interruption and echo handling.** Keep enough outgoing audio
  across chunks for [echo suppression](../src/agent_assistant/audio/playback_reference.py).
  Test Stop, skip speech, typed follow-ups, Live interruption and Wake with speakers.
  No queued audio from the previous reply should play after an interruption.
- [ ] **9. Add mathematical speech.** Use the [shared parser](../src/agent_assistant/math/parser.py)
  to recognize whole equations before sentence splitting. Convert each expression
  to spoken words once, preserving grouping and the original chat text. Test both
  voices against the [math examples](MATH_AND_MARKDOWN.md#acceptance-examples).

## Acceptance checks

- [ ] Aim for first audible speech within **500–800 ms** of the first speakable
  segment on a warm engine. Report Ollama latency separately. Confirm device
  playback by listening as well as measuring callback timing.
- [ ] Replay short answers, long explanations and multiline math through both
  engines. Compare timing and playback gaps with the baseline under the same load.
- [ ] Run the [development checks](../README.md#development-checks) and verify
  the CLI, chat and overlay with speech enabled and disabled.
