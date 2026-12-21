import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock

import numpy as np
import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.audio.config import WHISPER_THREADS
from agent_assistant.audio.recorder import DefaultAudioRecorder, find_microphone, input_devices
from agent_assistant.audio.wake import WakeListener
from agent_assistant.config import (
    DEFAULT_MODEL,
    DEFAULT_PERSONA,
    DEFAULT_TTS_ENABLED,
    OLLAMA_HOST,
    PERSONAS,
    system_prompt,
)
from agent_assistant.hardware import whisper_backend
from agent_assistant.interfaces.output import AssistantState, Output
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.llm.reply import Reply, SpeechStream
from agent_assistant.personas.base import Persona
from agent_assistant.preferences import Preferences
from agent_assistant.speech.recognizer import TURBO_MODEL, SpeechRecognizer
from agent_assistant.speech.synthesizer import SpeechSynthesizer


class Application:
    """Coordinate one conversation across text, voice, and playback workers."""

    def __init__(
        self, preferences_path: Path | None = None, *, output: Output | None = None
    ) -> None:
        self.output = output or Terminal()
        self.models: list[str] = []
        self.current_turn: Future | None = None
        self._preferences_path = preferences_path
        self.preferences = Preferences.load(preferences_path) if preferences_path else Preferences()
        self._cleanup = ExitStack()
        self._turn = Lock()
        self._cancelled = Event()
        self._audio_stop = Event()
        tts = self.preferences.tts_enabled
        self._tts_enabled = DEFAULT_TTS_ENABLED if tts is None else tts
        # Serialize rendering and voice changes, even after the console returns.
        self._speech_worker = self._cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        self.persona = self.preferences.persona or DEFAULT_PERSONA

    def remember(self, **changes: str | int | None) -> None:
        self.preferences = replace(self.preferences, **changes)
        if self._preferences_path:
            try:
                self.preferences.save(self._preferences_path)
            except OSError as error:
                print(f"Settings applied, but could not save preferences. {error}")

    def _restore_model(self, llm: OllamaClient) -> None:
        """Respect saved choices without pulling a model or guessing between alternatives."""
        try:
            models = llm.list_models()
            self.models = models
            if override := os.getenv("OLLAMA_MODEL"):
                llm.set_model(override)
                return
            saved = self.preferences.model
            candidates = [saved, DEFAULT_MODEL]
            if len(models) == 1:
                candidates.append(models[0])
            checked = set()
            for name in candidates:
                if not name or name.removesuffix(":latest") in checked:
                    continue
                checked.add(name.removesuffix(":latest"))
                if not any(
                    m.removesuffix(":latest") == name.removesuffix(":latest") for m in models
                ):
                    if name == saved:
                        print(f"Saved model {name} is unavailable.")
                    continue
                try:
                    llm.set_model(name)
                    return
                except ValueError as error:
                    print(error)
        except (ConnectionError, HTTPError, RequestError, ResponseError, ValueError) as error:
            print(f"Cannot check Ollama models. Retry with /model. {error}")
        else:
            if models:
                print("Choose a chat model with /model <name> from " + ", ".join(models))
            else:
                print("No models installed. Run 'ollama pull <name>', then /model <name>.")
        llm.set_model("")

    def _speaker(self) -> SpeechSynthesizer:
        profile = PERSONAS[self.persona]
        try:
            speaker = SpeechSynthesizer(
                engine=profile.engine, voice=profile.voice, speed=profile.speed
            )
            speaker.select_voice(profile)
            return speaker
        except (OSError, ValueError) as error:
            if self.persona == DEFAULT_PERSONA:
                raise
            print(f"Cannot restore {profile.name}, using {DEFAULT_PERSONA}. {error}")
            self.persona = DEFAULT_PERSONA
            return SpeechSynthesizer()

    def start(self) -> None:
        # Register cleanup as resources become available, including partial startup.
        prefs = self.preferences
        llm = OllamaClient(model="", host=OLLAMA_HOST)
        self._cleanup.callback(llm.close)
        self._restore_model(llm)
        if prefs.thinking is not None:
            llm.set_thinking_enabled(prefs.thinking)
            if prefs.thinking and not llm.supports_thinking:
                print("Thinking requested but unavailable on this model.")
        print(f"Ollama model: {llm.model or 'none selected'} | Host: {OLLAMA_HOST}")
        self.audio_recorder = DefaultAudioRecorder()

        backend = whisper_backend()
        gpu = backend != "CPU"
        precision = "float16" if gpu else "int8"
        print(
            f"Whisper model: {TURBO_MODEL} | {backend} {precision} | {WHISPER_THREADS} CPU threads"
        )
        self.speech_recognizer = SpeechRecognizer(
            cpu_threads=WHISPER_THREADS,
            device="cuda" if gpu else "cpu",
            compute_type=precision,
            cpu_fallback=gpu,
        )
        self.speech_synthesizer = self._speaker()
        self.conversation = Conversation(llm=llm, system_prompt=system_prompt(self.persona))
        self._worker = self._cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        self._cleanup.callback(self.interrupt)
        self.wake_listener = WakeListener(
            self.audio_recorder,
            self._wake_turn,
            self.interrupt,
            playback=self.speech_synthesizer.playback,
            cue=self.output.cue,
            report_error=self.output.error,
            turn_pending=self.turn_pending,
        )
        self._cleanup.callback(self.wake_listener.mute)
        self.wake_listener.set_persona(PERSONAS[self.persona])
        if prefs.microphone is not None or prefs.microphone_name:
            try:
                self.microphone(prefs.microphone_name or str(prefs.microphone), restore=True)
            except (sd.PortAudioError, ValueError, OSError, OverflowError) as error:
                print(f"Cannot restore microphone, using system default. {error}")

    def stop(self) -> None:
        # Stop new recordings, interrupt playback and drain the worker before Ollama.
        self._cleanup.close()

    def prompt(self, text: str) -> str:
        self.skip_audio()
        with self._turn:
            return self._reply(text)

    @property
    def tts_enabled(self) -> bool:
        return self._tts_enabled

    @tts_enabled.setter
    def tts_enabled(self, enabled: bool) -> None:
        self._tts_enabled = enabled
        if not enabled:
            self.skip_audio()

    def skip_audio(self) -> None:
        self._audio_stop.set()

    def _reply(self, text: str, stop: Event | None = None) -> str:
        speech = None
        if self.tts_enabled:
            self.skip_audio()
            speech = SpeechStream(self.speech_synthesizer, self._speech_worker, output=self.output)
            self._audio_stop = speech.stop

        return Reply(
            conversation=self.conversation,
            question=text,
            assistant_name=PERSONAS[self.persona].name,
            stop=stop,
            speech=speech,
            output=self.output,
        ).run()

    def reset_chat(self) -> None:
        with self._turn:
            self.conversation.reset()

    def select_model(self, name: str) -> None:
        llm = self.conversation.llm
        if llm.is_current_model(name):
            return
        self.interrupt()
        with self._turn:
            llm.set_model(name)

    def select_persona(self, key: str) -> Persona:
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
    def effect(self) -> str:
        return self.speech_synthesizer.effect

    def select_effect(self, key: str) -> None:
        self.speech_synthesizer.effect = key

    def microphone(self, query: str, *, restore: bool = False) -> None:
        devices = input_devices()
        mic = self.audio_recorder
        if not query:
            if not devices:
                print("No microphone inputs available.")
            for device, name in devices.items():
                marker = "*" if mic.device == device else " "
                print(f"{marker} {device}  {name}")
            return

        saved = (
            self.preferences.microphone if restore and self.preferences.microphone_name else None
        )
        device = find_microphone(devices, query, saved_id=saved)
        sd.check_input_settings(
            device=device, channels=1, dtype="float32", samplerate=mic.sample_rate
        )
        listener = self.wake_listener
        resume = not restore and listener.active and mic.device != device
        if resume:
            listener.mute()
        mic.device = device
        if resume:
            listener.start()
        if not restore:
            self.remember(microphone=device, microphone_name=devices[device])
        print(f"Mic {device} — {devices[device]}")

    def start_wake(self) -> None:
        self.tts_enabled = True
        self.wake_listener.start(live=False)

    def start_live(self) -> None:
        self.tts_enabled = True
        self.wake_listener.start(live=True)

    def mute(self) -> None:
        self.wake_listener.mute()

    def push_to_talk(self, capture: Callable[[], None]) -> None:
        """Pause the hands-free listener for an exclusive manual session."""
        mic = self.audio_recorder
        resume = self.wake_listener.active
        self.mute()
        try:
            self.interrupt()
            self.tts_enabled = True
            print(f"Push-to-talk mic {mic.device}. Use /mic to switch.")
            capture()
        finally:
            if resume:
                self.wake_listener.start()

    def interrupt(self) -> None:
        self._cancelled.set()
        self.skip_audio()

    def _wake_turn(self, audio: np.ndarray) -> Future[None] | None:
        if not self.wake_listener.stop.is_set():
            return self.submit_voice(audio, speech_confirmed=True)

    def change_selection(self, *, model: str, persona: str) -> Future[None]:
        """Keep model inspection and voice loading off the interface thread."""

        def apply() -> None:
            if not self.conversation.llm.is_current_model(model):
                self.select_model(model)
                self.remember(model=model)
            if persona != self.persona:
                self.select_persona(persona)
                self.remember(persona=persona)

        return self._worker.submit(apply)

    def turn_pending(self) -> bool:
        """Check the latest worker turn without waiting for generation or playback."""
        job = self.current_turn
        return job is not None and not job.done()

    def submit_text(self, text: str) -> Future[str]:
        """Run a cancellable desktop turn on the existing serial worker."""
        self.interrupt()
        self._cancelled = Event()
        self.current_turn = self._worker.submit(self._text_turn, text, self._cancelled)
        return self.current_turn

    def _text_turn(self, text: str, stop: Event) -> str:
        with self._turn:
            return self._reply(text, stop)

    def submit_voice(self, audio: np.ndarray, *, speech_confirmed: bool = False) -> Future[None]:
        self.interrupt()
        self._cancelled = Event()
        self.current_turn = self._worker.submit(
            self._voice_turn, audio, self._cancelled, speech_confirmed
        )
        return self.current_turn

    def _voice_turn(self, audio: np.ndarray, stop: Event, speech_confirmed: bool) -> None:
        with self._turn:
            if stop.is_set():
                return
            try:
                self.output.cue("sent")
                if stop.is_set():
                    return
                self._process_voice(audio, stop, speech_confirmed)
            except Exception as error:  # noqa: BLE001
                # A failed background turn must leave text chat available.
                if not stop.is_set():
                    self.output.error(f"Voice turn failed: {error}")

    def _process_voice(self, audio: np.ndarray, stop: Event, speech_confirmed: bool) -> None:
        with self.output.status(AssistantState.TRANSCRIBING):
            # Wake capture already confirmed speech with Silero.
            text = self.speech_recognizer.transcribe(
                self.audio_recorder.resample(audio), vad_filter=not speech_confirmed
            )
        if stop.is_set():
            return
        if not text:
            duration = len(audio) / self.audio_recorder.sample_rate
            peak = abs(audio).max() if len(audio) else 0
            self.output.error(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")
            return
        self.output.transcription(text)
        self._reply(text, stop)
