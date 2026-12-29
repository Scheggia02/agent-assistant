import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

import numpy as np
import sounddevice as sd

from agent_assistant.audio.config import (
    FRAME_MS,
    MODEL_ROOT,
    PCM16,
    PCM16_SCALE,
    SPEECH_HZ,
    VoiceDetection,
)
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import AudioRecorder, audio_level
from agent_assistant.config import DEFAULT_PERSONA, PERSONAS
from agent_assistant.interfaces.output import Cue
from agent_assistant.personas.persona import Persona

LIVE_PREROLL_MS = 400
LIVE_START_FRAMES = 2
LIVE_ECHO_TAIL_MS = 240
MAX_RECORDING_MS = 60000
INPUT_REPORT_MS = 6000
DEBUG_REPORT_MS = 2000
INPUT_TIMEOUT_SECONDS = 3
INPUT_QUEUE_SIZE = 64
QUIET_PEAK = 0.001
VAD_FRAME_SAMPLES = 640

# Sherpa keyword spotting.
KEYWORD_THREADS = 1
KEYWORD_PATHS = 16  # Keep less common names like Metis in the search.
KEYWORD_SCORE = 3.5

CUE_HZ = 880
CUE_MS = 100
CUE_VOLUME = 0.12
MODELS = MODEL_ROOT / "wake"

KEYWORD_MODEL = MODELS / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


class SpeechDetector:
    """Run the local Silero model on successive PCM frames of one utterance."""

    def __init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(MODELS / "silero_vad.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.rate = np.array(SPEECH_HZ, dtype=np.int64)
        self.reset_states()

    def reset_states(self) -> None:
        # Silero recurrent state dimensions: layers, batch, hidden units.
        self.h = np.zeros((2, 1, 64), dtype=np.float32)
        self.c = np.zeros_like(self.h)

    def predict(self, pcm: np.ndarray, *, frame_size: int) -> float:
        scores = []
        for frame in pcm.reshape(-1, frame_size):
            inputs = {
                "input": frame[None, :].astype(np.float32) / PCM16.max,
                "sr": self.rate,
                "h": self.h,
                "c": self.c,
            }
            score, self.h, self.c = self.model.run(None, inputs)
            scores.append(np.asarray(score).item())
        return float(np.mean(scores))


class NameDetector:
    """Listen for the active persona’s wake phrase."""

    def __init__(self, profile: Persona, threshold: float) -> None:
        from sentencepiece import SentencePieceProcessor
        from sherpa_onnx import KeywordSpotter

        folder = KEYWORD_MODEL
        if not all((folder / name).is_file() for name in ("tokens.txt", "bpe.model")):
            raise FileNotFoundError("Run bash scripts/setup_wake.sh for named wake phrases")
        suffix = "-epoch-12-avg-2-chunk-16-left-64.onnx"
        tokenizer = SentencePieceProcessor(model_file=str(folder / "bpe.model"))
        pieces = tokenizer.encode_as_pieces(profile.wake_phrase.upper())
        # Sherpa reads the tokenized phrase from a file during initialization.
        with TemporaryDirectory() as folder_tmp:
            keywords = Path(folder_tmp) / "keywords.txt"
            keywords.write_text(" ".join(pieces) + "\n", encoding="utf-8")
            self.model = KeywordSpotter(
                tokens=str(folder / "tokens.txt"),
                encoder=str(folder / ("encoder" + suffix)),
                decoder=str(folder / ("decoder" + suffix)),
                joiner=str(folder / ("joiner" + suffix)),
                keywords_file=str(keywords),
                num_threads=KEYWORD_THREADS,
                max_active_paths=KEYWORD_PATHS,
                keywords_score=KEYWORD_SCORE,
                keywords_threshold=threshold,
            )

    def reset(self) -> None:
        self.stream = self.model.create_stream()

    def predict(self, pcm: np.ndarray) -> bool:
        self.stream.accept_waveform(SPEECH_HZ, pcm.astype(np.float32) / PCM16_SCALE)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
            if self.model.get_result(self.stream):
                self.model.reset_stream(self.stream)
                return True
        return False


class WakeListener:
    def __init__(
        self,
        recorder: AudioRecorder,
        send: Callable[[np.ndarray], Future[None] | None],
        interrupt: Callable[[], None] | None = None,
        *,
        playback: PlaybackReference | None = None,
        detection: VoiceDetection | None = None,
        cue: Callable[[Cue], None] = lambda _: None,
        report_error: Callable[[str], None] = print,
        turn_pending: Callable[[], bool] = lambda: False,
    ) -> None:
        self.detection = detection or VoiceDetection()
        self._keyword_threshold = self.detection.keyword_threshold
        self.report_error = report_error
        self.turn_pending = turn_pending
        self.recording_level: float | None = None
        self.cue = cue
        self.playback = playback
        self.debug = os.getenv("WAKE_DEBUG") == "1"
        self.interrupt = interrupt
        self.recorder = recorder
        self.live = False
        self.ready = False
        self.quiet_input = False
        self.send = send
        self.stop = Event()
        self.thread = None
        self.profile = PERSONAS[DEFAULT_PERSONA]
        self.detector = None
        self.vad = None
        self.report_input = True

    @property
    def active(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def set_persona(self, profile: Persona) -> None:
        if profile == self.profile:
            return
        resume = self.active
        self.mute()
        self.profile = profile
        self.detector = None
        if resume:
            self.start()

    @property
    def mic_label(self) -> str | int:
        return "default" if self.recorder.device is None else self.recorder.device

    def start(self, *, live: bool | None = None) -> None:
        if live is not None and live != self.live:
            self.mute()
            self.live = live
        if self.active:
            return
        self.stop.clear()
        self.report_input = True
        self.thread = Thread(target=self._listen, daemon=True)
        self.thread.start()

    def mute(self) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.thread = None

    def _load(self):
        if self.vad is None:
            self.vad = SpeechDetector()
        threshold = self.detection.keyword_threshold
        self.detector = NameDetector(self.profile, threshold)
        self._keyword_threshold = threshold

    @contextmanager
    def _stream(self):
        chunks = Queue(maxsize=INPUT_QUEUE_SIZE)

        def capture(data, count, timing, status):
            # PortAudio reuses this memory as soon as the callback returns.
            with suppress(Full):  # Never block the audio thread if inference falls behind.
                chunks.put_nowait(data[:, 0].copy())

        # Let JACK choose the native block size, as in manual push-to-talk.
        with sd.InputStream(
            device=self.recorder.device,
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
                if monotonic() - last_input >= INPUT_TIMEOUT_SECONDS:
                    raise RuntimeError(
                        f"No audio from microphone {self.mic_label} "
                        f"for {INPUT_TIMEOUT_SECONDS} seconds"
                    ) from None
                continue
            last_input = monotonic()
            pending = np.concatenate((pending, chunk))
            while len(pending) >= size and not self.stop.is_set():
                raw, pending = pending[:size], pending[size:]
                pcm = np.clip(self.recorder.resample(raw) * PCM16.max, PCM16.min, PCM16.max)
                yield raw, pcm.astype(np.int16)

    def _wait(self):
        assert self.detector is not None
        self.detector.reset()
        peak = 0.0
        debug_peak = 0.0
        debug_frames = 0
        with self._stream() as stream:
            for index, (raw, pcm) in enumerate(self._frames(stream), start=1):
                if index == 1:
                    if self.report_input:
                        self.cue("armed")
                    print(
                        f'\nMic {self.mic_label} ready. Say "{self.profile.wake_phrase}", '
                        "then wait for the tone. Type /mute to stop.",
                        flush=True,
                    )
                # Only the listener thread replaces Sherpa, between wake attempts.
                if self.detection.keyword_threshold != self._keyword_threshold:
                    self._load()
                    self.detector.reset()
                playing = self.playback is not None and self.playback.active
                if playing and self.playback is not None:
                    pcm = self.playback.suppress(pcm)
                if self.detector.predict(pcm):
                    # Terminal.clear_status()
                    print("Wake phrase detected.", flush=True)
                    return True
                if self.debug and playing:
                    debug_peak = max(debug_peak, float(np.max(np.abs(raw))))
                    debug_frames += 1
                    if debug_frames * FRAME_MS >= DEBUG_REPORT_MS:
                        print(
                            f"Playback | mic {self.mic_label} peak {debug_peak:.4f}",
                            flush=True,
                        )
                        debug_frames = 0
                        debug_peak = 0.0
                if self.report_input:
                    peak = max(peak, float(np.max(np.abs(raw))))
                    if index * FRAME_MS >= INPUT_REPORT_MS:
                        print(f"Mic {self.mic_label} peak {peak:.4f}", flush=True)
                        if peak < QUIET_PEAK:
                            print("Very quiet input. Check microphone selection and mute.")
                        self.report_input = False
        return False

    def _cue(self):
        rate = self.recorder.sample_rate
        t = np.arange(rate * CUE_MS // 1000) / rate
        tone = CUE_VOLUME * np.sin(2 * np.pi * CUE_HZ * t) * np.hanning(len(t))
        sd.play(tone.astype(np.float32), samplerate=rate, blocking=True)

    def _capture(self) -> np.ndarray | None:
        assert self.vad is not None
        self.vad.reset_states()
        frames = []
        last_voice = 0
        detection = self.detection
        with self._stream() as stream:
            for raw, pcm in self._frames(stream):
                self.recording_level = audio_level(raw)
                frames.append(raw.copy())
                # Once speech starts, quieter syllables should reset the silence timer.
                threshold = detection.speech_continue if last_voice else detection.speech_start
                if self.vad.predict(pcm, frame_size=VAD_FRAME_SAMPLES) >= threshold:
                    last_voice = len(frames)
                if not last_voice and len(frames) * FRAME_MS >= detection.wait_ms:
                    print(f"No speech detected. Say {self.profile.wake_phrase} to try again.")
                    return None
                if last_voice and (len(frames) - last_voice) * FRAME_MS >= detection.silence_ms:
                    break

                if len(frames) * FRAME_MS >= MAX_RECORDING_MS:
                    print(
                        f"Reached {MAX_RECORDING_MS // 1000}s without a full pause. "
                        "Request cancelled. Try a shorter request or /v."
                    )
                    return None
        if last_voice and not self.stop.is_set():
            return np.concatenate(frames)
        return None

    def _live(self):
        """Keep one input stream open, discarding audio during the assistant's turn."""
        if self.vad is None:
            if not (MODELS / "silero_vad.onnx").is_file():
                raise FileNotFoundError("Run bash scripts/setup_wake.sh to enable Live mode.")
            self.vad = SpeechDetector()
        self.vad.reset_states()
        preroll = deque(maxlen=LIVE_PREROLL_MS // FRAME_MS)
        frames = []
        detection = self.detection
        voiced = quiet = tail = 0
        pending = None
        quiet_frames = 0
        with self._stream() as stream:
            print(
                f"Live conversation on mic {self.mic_label}. Speak freely. /mute to stop.",
                flush=True,
            )
            for raw, pcm in self._frames(stream):
                if (
                    self.turn_pending()
                    or (pending is not None and not pending.done())
                    or (self.playback is not None and self.playback.active)
                ):
                    if self.ready:
                        self.ready = self.quiet_input = False
                        self.recording_level = None
                        frames.clear()
                        preroll.clear()
                        voiced = quiet = quiet_frames = 0
                        self.vad.reset_states()
                    tail = LIVE_ECHO_TAIL_MS
                    continue
                if tail:
                    if tail == LIVE_ECHO_TAIL_MS:
                        self.cue("ready")
                    tail = max(0, tail - FRAME_MS)
                    self.ready = not tail
                    continue

                if not self.ready:
                    self.cue("ready")
                    self.ready = True

                # Flag muted or disconnected inputs without treating silence as an error.
                quiet_frames = quiet_frames + 1 if np.max(np.abs(raw)) < QUIET_PEAK else 0
                self.quiet_input = quiet_frames * FRAME_MS >= INPUT_REPORT_MS
                score = self.vad.predict(pcm, frame_size=VAD_FRAME_SAMPLES)
                if not frames:
                    # Keep one set of thresholds and timers for the entire utterance.
                    detection = self.detection
                    preroll.append(raw.copy())
                    voiced = voiced + 1 if score >= detection.speech_start else 0
                    if voiced < LIVE_START_FRAMES:
                        continue
                    frames.extend(preroll)
                    preroll.clear()
                    print("Listening...", flush=True)
                else:
                    quiet = 0 if score >= detection.speech_continue else quiet + FRAME_MS
                    frames.append(raw.copy())
                self.recording_level = audio_level(raw)
                too_long = len(frames) * FRAME_MS >= MAX_RECORDING_MS
                if quiet < detection.silence_ms and not too_long:
                    continue
                if too_long:
                    self.report_error("Recording too long. Try a shorter request.")
                elif not self.stop.is_set():
                    pending = self.send(np.concatenate(frames))
                self.recording_level = None
                frames.clear()
                voiced = quiet = 0
                self.vad.reset_states()

    def _listen(self):
        try:
            if self.live:
                self._live()
                return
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
                self.recording_level = 0.0
                audio = self._capture()
                if audio is None and not self.stop.is_set():
                    self.cue("error")
                # Dispatch without blocking wake detection during the reply.
                if audio is not None and not self.stop.is_set():
                    try:
                        self.send(audio)
                    except RuntimeError as error:
                        print(f"Voice turn failed: {error}")
                self.recording_level = None
        except Exception as error:  # noqa: BLE001 - surface thread failures and keep manual input available
            self.report_error(f"Listening stopped: {error}")
        finally:
            self.ready = self.quiet_input = False
            self.recording_level = None
