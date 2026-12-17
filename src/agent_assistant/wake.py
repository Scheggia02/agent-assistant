import os
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import monotonic

import numpy as np
import sounddevice as sd

from .config import PERSONAS

FRAME_MS = 80  # openWakeWord expects 1,280 samples at 16 kHz.
SILENCE_MS = 1440
SPEECH_START = 0.5
SPEECH_CONTINUE = 0.25
SPEECH_TIMEOUT_MS = 4000
MAX_RECORDING_MS = 60000
INPUT_REPORT_MS = 6000
MODELS = Path(__file__).resolve().parents[2] / "models" / "wake"


KEYWORD_MODEL = MODELS / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


class NameDetector:
    """Expose keyword matches through the same interface as openWakeWord."""

    def __init__(self, profile):
        from sherpa_onnx import KeywordSpotter

        folder = KEYWORD_MODEL
        if not (folder / "tokens.txt").is_file():
            raise FileNotFoundError("Run bash scripts/setup_wake.sh for named wake phrases")
        suffix = "-epoch-12-avg-2-chunk-16-left-64.onnx"
        # Sherpa reads the tokenized phrase from a file during initialization.
        with NamedTemporaryFile(mode="w", encoding="utf-8") as keywords:
            keywords.write(profile.wake_tokens + "\n")
            keywords.flush()
            self.model = KeywordSpotter(
                tokens=str(folder / "tokens.txt"),
                encoder=str(folder / ("encoder" + suffix)),
                decoder=str(folder / ("decoder" + suffix)),
                joiner=str(folder / ("joiner" + suffix)),
                keywords_file=keywords.name,
                num_threads=1,
                keywords_score=1.5,
                keywords_threshold=0.15,
            )

    def reset(self):
        self.stream = self.model.create_stream()

    def predict(self, pcm):
        self.stream.accept_waveform(16000, pcm.astype(np.float32) / 32768)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
            if self.model.get_result(self.stream):
                self.model.reset_stream(self.stream)
                return {"match": 1.0}
        return {"match": 0.0}


class WakeListener:
    def __init__(self, recorder, send, interrupt=None, *, playback=None):
        self.playback = playback
        self.debug = os.getenv("WAKE_DEBUG") == "1"
        self.interrupt = interrupt
        self.recorder = recorder
        self.device = recorder.device
        self.send = send
        self.stop = Event()
        self.thread = None
        self.profile = PERSONAS["jarvis"]
        self.detector = None
        self.report_input = True

    @property
    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def set_persona(self, profile):
        if profile == self.profile:
            return
        resume = self.active
        self.mute()
        self.profile = profile
        self.detector = None
        if resume:
            self.start()

    def select_device(self, device):
        """Check the new input before releasing a working microphone."""
        info = sd.query_devices(device, "input")
        sd.check_input_settings(device=device, channels=1, dtype="float32",
                                samplerate=self.recorder.sample_rate)
        self.mute()
        self.device = device
        print(f"Wake mic {device} — {info['name']}")

    def start(self):
        if self.active:
            return
        self.stop.clear()
        self.report_input = True
        self.thread = Thread(target=self._listen, daemon=True)
        self.thread.start()

    def mute(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.thread = None

    def _load(self):
        from openwakeword.model import Model
        from openwakeword.vad import VAD

        self.vad = VAD(str(MODELS / "silero_vad.onnx"))
        # Older installations may only have the original Jarvis detector.
        if self.profile != PERSONAS["jarvis"] or (KEYWORD_MODEL / "tokens.txt").is_file():
            self.detector = NameDetector(self.profile)
            return
        self.detector = Model(
            wakeword_models=[str(MODELS / "hey_jarvis_v0.1.onnx")],
            melspec_model_path=str(MODELS / "melspectrogram.onnx"),
            embedding_model_path=str(MODELS / "embedding_model.onnx"),
            inference_framework="onnx",
        )

    @contextmanager
    def _stream(self):
        chunks = Queue(maxsize=64)

        def capture(data, count, timing, status):
            # PortAudio reuses this memory as soon as the callback returns.
            try:
                chunks.put_nowait(data[:, 0].copy())
            except Full:
                pass  # Never block the audio thread if inference falls behind.

        # Let JACK choose the native block size, as in manual push-to-talk.
        with sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=self.recorder.sample_rate,
            dtype="float32",
            callback=capture,
        ):
            yield chunks

    def _frames(self, chunks):
        size = self.recorder.sample_rate * FRAME_MS // 1000
        pending = np.empty(0, dtype=np.float32)
        last_input = monotonic()
        while not self.stop.is_set():
            try:
                chunk = chunks.get(timeout=FRAME_MS / 1000)
            except Empty:
                if monotonic() - last_input >= 3:
                    raise RuntimeError(f"No audio from microphone {self.device} for 3 seconds")
                continue
            last_input = monotonic()
            pending = np.concatenate((pending, chunk))
            while len(pending) >= size and not self.stop.is_set():
                raw, pending = pending[:size], pending[size:]
                pcm = np.clip(self.recorder.resample(raw) * 32767, -32768, 32767)
                yield raw, pcm.astype(np.int16)

    def _wait(self):
        self.detector.reset()
        peak = best = previous = 0.0
        debug_peak = debug_score = 0.0
        debug_frames = 0
        with self._stream() as stream:
            for index, (raw, pcm) in enumerate(self._frames(stream), start=1):
                if index == 1:
                    print(f'\nMic {self.device} ready. Say "{self.profile.wake_phrase}", '
                          'then wait for the tone. Type /mute to stop.', flush=True)
                playing = self.playback is not None and self.playback.active
                if playing:
                    pcm = self.playback.suppress(pcm)
                score = float(max(self.detector.predict(pcm).values()))
                if self.debug and playing:
                    debug_peak = max(debug_peak, float(np.max(np.abs(raw))))
                    debug_score = max(debug_score, score)
                    debug_frames += 1
                    if debug_frames * FRAME_MS >= 2000:
                        print(f"Playback | mic {self.device} peak {debug_peak:.4f} | "
                              f"wake score {debug_score:.4f}", flush=True)
                        debug_frames = 0
                        debug_peak = debug_score = 0.0
                # Accept a sustained weaker match without triggering on a single spike.
                strong, sustained = (0.42, 0.24) if playing else (0.5, 0.3)
                if score >= strong or min(previous, score) >= sustained:
                    print("Wake phrase detected.", flush=True)
                    return True
                previous = score
                if self.report_input:
                    peak = max(peak, float(np.max(np.abs(raw))))
                    best = max(best, score)
                    if index * FRAME_MS >= INPUT_REPORT_MS:
                        print(f"Mic {self.device} peak {peak:.4f} | "
                              f"Best wake score {best:.4f}", flush=True)
                        if peak < 0.001:
                            print("Very quiet input. Check microphone selection and mute.")
                        self.report_input = False
        return False

    def _cue(self):
        rate = self.recorder.sample_rate
        t = np.arange(rate // 10) / rate
        tone = 0.12 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))
        sd.play(tone.astype(np.float32), samplerate=rate, blocking=True)

    def _capture(self):
        self.vad.reset_states()
        frames = []
        last_voice = 0
        with self._stream() as stream:
            for raw, pcm in self._frames(stream):
                frames.append(raw.copy())
                # Once speech starts, quieter syllables should reset the silence timer.
                threshold = SPEECH_CONTINUE if last_voice else SPEECH_START
                if self.vad.predict(pcm, frame_size=640) >= threshold:
                    last_voice = len(frames)
                if not last_voice and len(frames) * FRAME_MS >= SPEECH_TIMEOUT_MS:
                    print(f"No speech detected. Say {self.profile.wake_phrase} to try again.")
                    return None
                if last_voice and (len(frames) - last_voice) * FRAME_MS >= SILENCE_MS:
                    break
                if len(frames) * FRAME_MS >= MAX_RECORDING_MS:
                    print(f"Reached {MAX_RECORDING_MS // 1000}s without a full pause. "
                          "Request cancelled. Try a shorter request or /v.")
                    return None
        if last_voice and not self.stop.is_set():
            return np.concatenate(frames)
        return None

    def _listen(self):
        try:
            if self.detector is None:
                self._load()
            while not self.stop.is_set() and self._wait():
                if self.stop.is_set():
                    break
                if self.interrupt is not None:
                    self.interrupt()
                self.report_input = False
                try:
                    self._cue()
                except (sd.PortAudioError, ValueError, OSError) as error:
                    print(f"Wake tone unavailable: {error}")
                if self.stop.is_set():
                    break
                print("Speak now.", flush=True)
                audio = self._capture()
                # Dispatch without blocking wake detection during the reply.
                if audio is not None and not self.stop.is_set():
                    try:
                        self.send(audio)
                    except Exception as error:
                        print(f"Voice turn failed: {error}")
        except Exception as error:
            print(f"Wake listening stopped: {error}. Use /v for manual input.")
