"""Hands-free microphone input. Wake listens for a name, Live listens for speech."""

import os
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np
import sounddevice as sd

from agent_assistant.audio.config import FRAME_MS, PCM16, PCM16_SCALE, VoiceDetectionData
from agent_assistant.audio.detectors import SPEECH_MODEL_PATH, SpeechDetector, WakeWordsDetector
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import AudioRecorder, audio_level
from agent_assistant.config import DEFAULT_PERSONA, PERSONAS
from agent_assistant.interfaces.output import Cue
from agent_assistant.personas.persona import Persona

LIVE_PREROLL_MS = 400
LIVE_START_FRAMES = 2
MAX_RECORDING_MS = 60000
INPUT_REPORT_MS = 6000
DEBUG_REPORT_MS = 2000
INPUT_TIMEOUT_SECONDS = 3
INPUT_QUEUE_SIZE = 64
QUIET_PEAK = 0.001

CUE_HZ = 880
CUE_MS = 100
CUE_VOLUME = 0.12


@dataclass
class _LiveRecording:
    """Audio for one Live request, including the lead-in before speech was confirmed."""

    detection_settings: VoiceDetectionData = field(default_factory=VoiceDetectionData)
    preroll: deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=LIVE_PREROLL_MS // FRAME_MS)
    )
    frames: list[np.ndarray] = field(default_factory=list)
    consecutive_speech_frames: int = 0
    trailing_silence_ms: int = 0
    interrupted_playback: bool = False

    @property
    def is_recording(self) -> bool:
        """Only confirmed speech moves audio from the lead-in buffer into frames."""
        return bool(self.frames)

    def add_frame(
        self, samples: np.ndarray, speech_score: float, settings: VoiceDetectionData
    ) -> bool:
        """Return True only on the frame that confirms the start of speech."""
        if self.is_recording:
            if speech_score >= self.detection_settings.speech_continue:
                self.trailing_silence_ms = 0
            else:
                self.trailing_silence_ms += FRAME_MS
            self.frames.append(samples.copy())
            return False

        # A single loud frame could be a click. Keep the lead-in so waiting for
        # consecutive speech frames doesn't cut off the first syllable.
        self.preroll.append(samples.copy())
        if speech_score >= settings.speech_start:
            self.consecutive_speech_frames += 1
        else:
            self.consecutive_speech_frames = 0

        if self.consecutive_speech_frames < LIVE_START_FRAMES:
            return False

        # Slider changes apply to the next recording, even during a long pause.
        self.detection_settings = settings
        self.frames.extend(self.preroll)
        self.preroll.clear()
        print("Listening...", flush=True)
        return True


class WakeListener:
    """Own the microphone on a background thread in either Wake or Live mode."""

    def __init__(
        self,
        recorder: AudioRecorder,
        stop_playback_audio: Callable[[], None],
        send: Callable[[np.ndarray], Future[None] | None],
        interrupt: Callable[[], None] | None = None,
        playback: PlaybackReference | None = None,
        detection: VoiceDetectionData | None = None,
        cue: Callable[[Cue], None] = lambda _: None,
        report_error: Callable[[str], None] = print,
        turn_pending: Callable[[], bool] = lambda: False,
    ) -> None:
        self.recorder = recorder
        self.playback = playback
        self.stop_playback_audio = stop_playback_audio
        self.submit_recording = send
        self.interrupt = interrupt
        self.turn_pending = turn_pending
        self.cue = cue
        self.report_error = report_error

        self.profile = PERSONAS[DEFAULT_PERSONA]
        self.detection_data = detection or VoiceDetectionData()
        self._loaded_keyword_threshold = self.detection_data.keyword_threshold
        self.wake_detector: WakeWordsDetector | None = None
        self.speech_detector: SpeechDetector | None = None

        self.thread: Thread | None = None
        self.stop_requested = Event()
        self.debug = os.getenv("WAKE_DEBUG") == "1"
        self._check_initial_input = True

        self.live = False
        self.ready = False
        self.is_input_quiet = False
        # The UI distinguishes standby (None) from a silent recording (0.0).
        self.recording_level: float | None = None

    @property
    def active(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def set_persona(self, profile: Persona) -> None:
        if profile == self.profile:
            return
        was_listening = self.active
        self.mute()
        self.profile = profile
        self.wake_detector = None
        if was_listening:
            self.start()

    @property
    def mic_label(self) -> str | int:
        return "default" if self.recorder.device is None else self.recorder.device

    def start(self, *, live: bool | None = None) -> None:
        """Start the requested mode, or resume the previous mode after a temporary mute."""
        if live is not None and live != self.live:
            self.mute()
            self.live = live
        if self.active:
            return
        self.stop_requested.clear()
        self._check_initial_input = True
        self.thread = Thread(target=self._run_listener, daemon=True)
        self.thread.start()

    def mute(self) -> None:
        self.stop_requested.set()
        if self.thread:
            self.thread.join()
            self.thread = None

    def _run_listener(self) -> None:
        """Report failures at the thread boundary so manual input remains usable."""
        try:
            if self.live:
                self._run_live_mode()
            else:
                self._run_wake_mode()
        except Exception as error:  # noqa: BLE001 - otherwise failures die on the listener thread.
            self.report_error(f"Listening stopped: {error}")
        finally:
            self.ready = self.is_input_quiet = False
            self.recording_level = None

    @contextmanager
    def _open_microphone(self) -> Iterator[Queue[np.ndarray]]:
        """Copy native-rate mono samples from PortAudio to the listener thread."""
        chunks: Queue[np.ndarray] = Queue(maxsize=INPUT_QUEUE_SIZE)

        def copy_input(samples, frame_count, timing, status):
            # PortAudio reuses this buffer after the callback. Drop a block if
            # inference falls behind rather than blocking the device thread.
            with suppress(Full):
                chunks.put_nowait(samples[:, 0].copy())

        # Let JACK choose its native block size. The listener assembles fixed frames.
        with sd.InputStream(
            device=self.recorder.device,
            channels=1,
            samplerate=self.recorder.sample_rate,
            dtype="float32",
            callback=copy_input,
        ):
            yield chunks

    def _read_audio_frames(
        self, chunks: Queue[np.ndarray]
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield native float samples for recording and 16 kHz PCM16 for detection."""
        samples_per_frame = self.recorder.sample_rate * FRAME_MS // 1000
        buffered_samples = np.empty(0, dtype=np.float32)
        last_input_time = monotonic()
        while not self.stop_requested.is_set():
            try:
                # A short timeout lets mute finish even if the device stops delivering audio.
                chunk = chunks.get(timeout=FRAME_MS / 1000)
            except Empty:
                if monotonic() - last_input_time >= INPUT_TIMEOUT_SECONDS:
                    raise RuntimeError(
                        f"No audio from microphone {self.mic_label} "
                        f"for {INPUT_TIMEOUT_SECONDS} seconds"
                    ) from None
                continue

            last_input_time = monotonic()
            buffered_samples = np.concatenate((buffered_samples, chunk))
            while len(buffered_samples) >= samples_per_frame and not self.stop_requested.is_set():
                samples = buffered_samples[:samples_per_frame]
                buffered_samples = buffered_samples[samples_per_frame:]
                resampled = self.recorder.resample(samples)
                pcm = np.clip(resampled * PCM16.max, PCM16.min, PCM16.max)
                yield samples, pcm.astype(np.int16)

    def _run_wake_mode(self) -> None:
        if self.wake_detector is None:
            self._load_wake_detectors()

        while not self.stop_requested.is_set():
            if not self._wait_for_wake_phrase() or self.stop_requested.is_set():
                return

            # Stop the previous reply before the tone. Reopen the mic after the
            # tone finishes so Whisper doesn't receive the cue as part of the prompt.
            if self.interrupt is not None:
                self.interrupt()
            self._check_initial_input = False
            try:
                self._play_wake_tone()
            except (sd.PortAudioError, ValueError, OSError) as error:
                print(f"Wake tone unavailable: {error}")
            if self.stop_requested.is_set():
                return

            print("Speak now.", flush=True)
            self.recording_level = 0.0
            audio = self._record_after_wake()
            if self.stop_requested.is_set():
                return
            if audio is None:
                self.cue("error")
            else:
                # Return to keyword detection immediately so another wake can interrupt.
                try:
                    self.submit_recording(audio)
                except RuntimeError as error:
                    print(f"Voice turn failed: {error}")
            self.recording_level = None

    def _load_wake_detectors(self) -> None:
        if self.speech_detector is None:
            self.speech_detector = SpeechDetector()
        threshold = self.detection_data.keyword_threshold
        self.wake_detector = WakeWordsDetector(self.profile, threshold)
        self._loaded_keyword_threshold = threshold

    def _wait_for_wake_phrase(self) -> bool:
        assert self.wake_detector is not None
        self.wake_detector.reset()
        initial_peak = playback_peak = 0.0
        playback_ms = 0
        with self._open_microphone() as chunks:
            for frame_number, (samples, pcm) in enumerate(self._read_audio_frames(chunks), start=1):
                # Announce readiness only after the device delivers real samples.
                if frame_number == 1:
                    self._announce_wake_ready()

                # The UI only replaces settings. Rebuild Sherpa here between frames.
                if self.detection_data.keyword_threshold != self._loaded_keyword_threshold:
                    self._load_wake_detectors()
                    self.wake_detector.reset()

                # Wake keeps listening during replies. Filter out the speaker's
                # contribution so the user can still interrupt by name.
                playback = self.playback
                if playback is not None and playback.active:
                    pcm = playback.suppress(pcm)
                if self.wake_detector.predict(pcm):
                    print("Wake phrase detected.", flush=True)
                    return True

                if self.debug and playback is not None and playback.active:
                    playback_peak = max(playback_peak, float(np.max(np.abs(samples))))
                    playback_ms += FRAME_MS
                    if playback_ms >= DEBUG_REPORT_MS:
                        print(
                            f"Playback | mic {self.mic_label} peak {playback_peak:.4f}", flush=True
                        )
                        playback_ms = 0
                        playback_peak = 0.0
                if self._check_initial_input:
                    initial_peak = max(initial_peak, float(np.max(np.abs(samples))))
                    if frame_number * FRAME_MS >= INPUT_REPORT_MS:
                        print(f"Mic {self.mic_label} peak {initial_peak:.4f}", flush=True)
                        if initial_peak < QUIET_PEAK:
                            print("Very quiet input. Check microphone selection and mute.")
                        self._check_initial_input = False
        return False

    def _announce_wake_ready(self) -> None:
        if self._check_initial_input:
            self.cue("armed")
        print(
            f'\nMic {self.mic_label} ready. Say "{self.profile.wake_phrase}", '
            "then wait for the tone. Type /mute to stop.",
            flush=True,
        )

    def _play_wake_tone(self) -> None:
        sample_rate = self.recorder.sample_rate
        seconds = np.arange(sample_rate * CUE_MS // 1000) / sample_rate
        # Fade both ends of the sine wave to avoid clicks.
        tone = CUE_VOLUME * np.sin(2 * np.pi * CUE_HZ * seconds) * np.hanning(len(seconds))
        sd.play(tone.astype(np.float32), samplerate=sample_rate, blocking=True)

    def _record_after_wake(self) -> np.ndarray | None:
        """Wait for speech, then keep recording until the user pauses or cancels."""
        assert self.speech_detector is not None
        self.speech_detector.reset_states()
        settings = self.detection_data
        frames = []
        last_speech_ms = 0
        with self._open_microphone() as chunks:
            for samples, pcm in self._read_audio_frames(chunks):
                self.recording_level = audio_level(samples)

                normalized_samples = pcm.astype(np.float32) / PCM16_SCALE
                frames.append(normalized_samples)
                elapsed_ms = len(frames) * FRAME_MS

                # After the first word, quieter syllables also restart the silence timer.
                threshold = settings.speech_continue if last_speech_ms else settings.speech_start

                speech_score = self.speech_detector.predict(pcm)
                if speech_score >= threshold:
                    last_speech_ms = elapsed_ms

                if not last_speech_ms and elapsed_ms >= settings.wait_ms:
                    print(f"No speech detected. Say {self.profile.wake_phrase} to try again.")
                    return None
                if last_speech_ms and elapsed_ms - last_speech_ms >= settings.silence_ms:
                    break
                if elapsed_ms >= MAX_RECORDING_MS:
                    print(
                        f"Reached {MAX_RECORDING_MS // 1000}s without a full pause. "
                        "Request cancelled. Try a shorter request or /v."
                    )
                    return None
        if last_speech_ms and not self.stop_requested.is_set():
            return np.concatenate(frames)
        return None

    def _run_live_mode(self) -> None:
        """Keep listening through replies so confirmed speech can interrupt playback."""
        if self.speech_detector is None:
            if not SPEECH_MODEL_PATH.is_file():
                raise FileNotFoundError("Run bash scripts/setup_wake.sh to enable Live mode.")
            self.speech_detector = SpeechDetector()

        self.speech_detector.reset_states()
        recording = _LiveRecording()
        quiet_input_ms = 0
        with self._open_microphone() as chunks:
            print(
                f"Started Live conversation on mic {self.mic_label}. Speak freely. /mute to stop.",
                flush=True,
            )
            for samples, pcm in self._read_audio_frames(chunks):
                playback = self.playback
                playing = playback is not None and playback.active

                # A typed request supersedes partial speech. After a voice interruption,
                # keep recording while the interrupted reply finishes shutting down.
                if self.turn_pending() and not playing and not recording.interrupted_playback:
                    if self.ready:
                        recording = _LiveRecording()
                        self.speech_detector.reset_states()
                        self.recording_level = None
                        self.ready = self.is_input_quiet = False
                        quiet_input_ms = 0
                    continue

                if not self.ready:
                    if not playing:
                        self.cue("ready")
                    self.ready = True

                # A nearly silent mic is a device warning, separate from a pause in speech.
                if np.max(np.abs(samples)) < QUIET_PEAK:
                    quiet_input_ms = quiet_input_ms + FRAME_MS
                else:
                    quiet_input_ms = 0

                # Store quiet input data
                self.is_input_quiet = quiet_input_ms >= INPUT_REPORT_MS

                # Filter the assistant's voice before both detection and recording.
                if playing and playback is not None:
                    pcm = playback.suppress(pcm)

                speech_score = self.speech_detector.predict(pcm)
                filtered_samples = pcm.astype(np.float32) / PCM16_SCALE
                speech_started = recording.add_frame(
                    filtered_samples, speech_score, self.detection_data
                )
                if speech_started and playing:
                    recording.interrupted_playback = True
                    self.stop_playback_audio()

                if not recording.is_recording:
                    continue

                self.recording_level = audio_level(samples)
                too_long = len(recording.frames) * FRAME_MS >= MAX_RECORDING_MS
                pause_complete = (
                    recording.trailing_silence_ms >= recording.detection_settings.silence_ms
                )
                if not pause_complete and not too_long:
                    continue

                if too_long:
                    self.report_error("Recording too long. Try a shorter request.")
                elif not self.stop_requested.is_set():
                    self.submit_recording(np.concatenate(recording.frames))

                self.recording_level = None
                recording = _LiveRecording()
                self.speech_detector.reset_states()
