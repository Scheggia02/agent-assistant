from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event, Lock

from agent_assistant.audio import DefaultAudioRecorder
from agent_assistant.audio_config import WHISPER_THREADS
from agent_assistant.config import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    PERSONAS,
    SYSTEM_PROMPT,
    system_prompt,
)
from agent_assistant.conversation import Conversation
from agent_assistant.hardware import whisper_backend
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.speech_recognizer import TURBO_MODEL, SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.spoken_reply import ReplyInterrupted, spoken_reply
from agent_assistant.terminal import status, stream_reply
from agent_assistant.wake import WakeListener


class Application:
    def __init__(self):
        self._cleanup = ExitStack()
        self._turn = Lock()
        self._cancelled = Event()
        self._audio_stop = Event()
        self._tts_enabled = False
        # Serialize rendering and voice changes, even after the console returns.
        self._speech_worker = self._cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        self.persona = "jarvis"

    def start(self):
        # Register cleanup as resources become available, including partial startup.
        llm = OllamaClient(model=OLLAMA_MODEL, host=OLLAMA_HOST)
        self._cleanup.callback(llm.close)
        self.conversation = Conversation(llm=llm, system_prompt=SYSTEM_PROMPT)
        self.audio_recorder = DefaultAudioRecorder()

        backend = whisper_backend()
        gpu = backend != "CPU"
        precision = "float16" if gpu else "int8"
        print(f"Whisper model: {TURBO_MODEL} | {backend} {precision} | {WHISPER_THREADS} CPU threads")
        self.speech_recognizer = SpeechRecognizer(
            cpu_threads=WHISPER_THREADS,
            device="cuda" if gpu else "cpu",
            compute_type=precision,
            cpu_fallback=gpu,
        )
        self.speech_synthesizer = SpeechSynthesizer()
        self._worker = self._cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        self._cleanup.callback(self.interrupt)
        self.wake_listener = WakeListener(
            self.audio_recorder,
            self._wake_turn,
            self.interrupt,
            playback=self.speech_synthesizer.playback,
        )
        self._cleanup.callback(self.wake_listener.mute)

    def stop(self):
        # Stop new recordings, interrupt playback and drain the worker before Ollama.
        self._cleanup.close()

    def prompt(self, text: str):
        self.skip_audio()
        with self._turn:
            return self._reply(text)

    @property
    def tts_enabled(self) -> bool:
        return self._tts_enabled

    @tts_enabled.setter
    def tts_enabled(self, enabled: bool):
        self._tts_enabled = enabled
        if not enabled:
            self.skip_audio()

    def skip_audio(self):
        self._audio_stop.set()

    def _reply(self, text, stop=None):
        if not self.tts_enabled:
            # A second wake phrase can still cancel a silent voice turn.
            def check_cancelled(_):
                if stop is not None and stop.is_set():
                    raise ReplyInterrupted

            try:
                return stream_reply(self.conversation, text, on_text=check_cancelled)
            except ReplyInterrupted:
                return ""

        self.skip_audio()
        self._audio_stop = Event()
        return spoken_reply(
            self.conversation,
            text,
            self.speech_synthesizer,
            stop,
            audio_stop=self._audio_stop,
            worker=self._speech_worker,
            background=stop is None,
        )

    def reset_chat(self):
        with self._turn:
            self.conversation.reset()

    def select_persona(self, key: str):
        profile = PERSONAS[key]
        if key != self.persona:
            self.interrupt()
            with self._turn:
                self._speech_worker.submit(self.speech_synthesizer.select_voice, profile).result()
                self.conversation.set_system_prompt(system_prompt(key))
                self.persona = key
            self.wake_listener.set_persona(profile)
        return profile

    @property
    def effect(self):
        return self.speech_synthesizer.effect

    def select_effect(self, key: str):
        self.speech_synthesizer.effect = key

    def start_wake(self, device: int | None = None):
        if device is not None:
            self.wake_listener.select_device(device)
        self.tts_enabled = True
        self.wake_listener.start()

    def mute(self):
        self.wake_listener.mute()

    def push_to_talk(self, device: int | None = None):
        # WakeListener keeps its own device selection after startup.
        mic = self.audio_recorder
        if device is not None:
            mic.device = device
        resume = self.wake_listener.active
        self.mute()
        try:
            self.interrupt()
            self.tts_enabled = True
            label = mic.device if mic.device is not None else "default"
            print(f"Push-to-talk mic {label}. Use /v <number> to switch.")
            voice_window(mic, self._submit_voice, self.interrupt)
        finally:
            if resume:
                self.start_wake()

    def interrupt(self):
        self._cancelled.set()
        self.skip_audio()

    def _wake_turn(self, audio):
        if not self.wake_listener.stop.is_set():
            return self._submit_voice(audio, speech_confirmed=True)

    def _submit_voice(self, audio, *, speech_confirmed=False):
        self.interrupt()
        self._cancelled = Event()
        return self._worker.submit(self._voice_turn, audio, self._cancelled, speech_confirmed)

    def _voice_turn(self, audio, stop, speech_confirmed):
        with self._turn:
            if stop.is_set():
                return
            try:
                self._process_voice(audio, stop, speech_confirmed)
            except Exception as error:  # noqa: BLE001
                # A failed background turn must leave text chat available.
                if not stop.is_set():
                    print(f"Voice turn failed: {error}")

    def _process_voice(self, audio, stop, speech_confirmed):
        with status("Transcribing..."):
            # Wake capture already confirmed speech with Silero.
            text = self.speech_recognizer.transcribe(
                self.audio_recorder.resample(audio), vad_filter=not speech_confirmed
            )
        if stop.is_set():
            return
        if not text:
            duration = len(audio) / self.audio_recorder.sample_rate
            peak = abs(audio).max() if len(audio) else 0
            print(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")
            return
        print(f"Transcription: {text}")
        self._reply(text, stop)
