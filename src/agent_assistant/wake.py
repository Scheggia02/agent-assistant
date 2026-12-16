from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np
import sounddevice as sd

FRAME_MS = 80  # openWakeWord expects 1,280 samples at 16 kHz.
SILENCE_MS = 960
SPEECH_TIMEOUT_MS = 4000
MAX_RECORDING_MS = 30000
INPUT_REPORT_MS = 6000
MODELS = Path(__file__).resolve().parents[2] / "models" / "wake"


class WakeListener:
    def __init__(self, recorder, send):
        self.recorder = recorder
        self.device = recorder.device
        self.send = send
        self.stop = Event()
        self.thread = None
        self.detector = None
        self.report_input = True

    @property
    def active(self):
        return self.thread is not None and self.thread.is_alive()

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
        with self._stream() as stream:
            for index, (raw, pcm) in enumerate(self._frames(stream), start=1):
                if index == 1:
                    print(f'\nMic {self.device} ready. Say "Hey Jarvis", '
                          'then wait for the tone. Type /mute to stop.', flush=True)
                score = float(max(self.detector.predict(pcm).values()))
                # Accept a sustained weaker match without triggering on a single spike.
                if score >= 0.5 or min(previous, score) >= 0.3:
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
                if self.vad.predict(pcm, frame_size=640) >= 0.5:
                    last_voice = len(frames)
                if not last_voice and len(frames) * FRAME_MS >= SPEECH_TIMEOUT_MS:
                    return None
                if last_voice and (len(frames) - last_voice) * FRAME_MS >= SILENCE_MS:
                    break
                if len(frames) * FRAME_MS >= MAX_RECORDING_MS:
                    break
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
                self.report_input = False
                try:
                    self._cue()
                except (sd.PortAudioError, ValueError, OSError) as error:
                    print(f"Wake tone unavailable: {error}")
                if self.stop.is_set():
                    break
                print("Speak now.", flush=True)
                audio = self._capture()
                if audio is None and not self.stop.is_set():
                    print("No speech detected. Say Hey Jarvis to try again.")
                # Both input streams are closed before transcription and playback.
                if audio is not None and not self.stop.is_set():
                    try:
                        self.send(audio)
                    except Exception as error:
                        print(f"Voice turn failed: {error}")
        except Exception as error:
            print(f"Wake listening stopped: {error}. Use /v for manual input.")
