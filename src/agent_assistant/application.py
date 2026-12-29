import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from threading import Event, RLock
from typing import TypeVar

import numpy as np
import sounddevice as sd
from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.audio.config import WHISPER_THREADS, VoiceDetection
from agent_assistant.audio.recorder import AudioRecorder, find_microphone, input_devices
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
from agent_assistant.interfaces.output import AssistantState, OutputInterface
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient, model_key
from agent_assistant.llm.reply import Reply, SpeechStream
from agent_assistant.personas.persona import Persona
from agent_assistant.preferences import Preferences
from agent_assistant.speech.recognizer import TURBO_MODEL, SpeechRecognizer
from agent_assistant.speech.synthesizer import SpeechSynthesizer
from agent_assistant.speech.voices import VoiceSettings

_T = TypeVar("_T")
_MODEL_ERRORS = (ConnectionError, HTTPError, RequestError, ResponseError, ValueError)


class Application:
    """Coordinate one conversation across text, voice, and playback workers."""

    def __init__(
        self, preferences_path: Path | None = None, *, output: OutputInterface | None = None
    ) -> None:
        self.output = output or Terminal()
        self._installed: dict[str, str] = {}
        self.current_turn: Future | None = None
        self._wake_job: Future | None = None
        self._preferences_path = preferences_path
        self.preferences = Preferences.load(preferences_path) if preferences_path else Preferences()
        self.persona = self.preferences.persona or DEFAULT_PERSONA
        tts = self.preferences.tts_enabled
        self._tts_enabled = DEFAULT_TTS_ENABLED if tts is None else tts

        self._stopped = False
        self._submission = RLock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")
        self._cancelled = Event()
        self._audio_stop = Event()
        # Serialize rendering and voice changes, even after the console returns.
        self._speech_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech")

    def start(self) -> None:
        """Inspect the chat model and wire audio without opening devices or loading weights."""
        prefs = self.preferences
        llm = OllamaClient(model="", host=OLLAMA_HOST)
        self.conversation = Conversation(
            llm=llm, system_prompt=system_prompt(self.persona), output=self.output
        )
        self._restore_model()

        if prefs.thinking is not None:
            llm.set_thinking_enabled(prefs.thinking)
            if prefs.thinking and not llm.supports_thinking:
                print("Thinking requested but unavailable on this model.")

        print(f"Ollama model: {llm.model or 'none selected'} | Host: {OLLAMA_HOST}")
        self.audio_recorder = AudioRecorder()

        self.speech_synthesizer = SpeechSynthesizer()
        if prefs.volume is not None:
            self.speech_synthesizer.playback.volume = prefs.volume

        self.speech_synthesizer.select_voice(self.voice_profile(self.persona))
        self.wake_listener = WakeListener(
            self.audio_recorder,
            self._wake_turn,
            self.interrupt,
            playback=self.speech_synthesizer.playback,
            detection=prefs.detection,
            cue=self.output.cue,
            report_error=self.output.error,
            turn_pending=lambda: (
                self.turn_pending() or self.conversation.pending_command is not None
            ),
        )
        self.wake_listener.set_persona(PERSONAS[self.persona])

    def stop(self) -> None:
        """Stop capture and drain both workers before closing Ollama, even on partial startup."""
        if self._stopped:
            return

        self._stopped = True
        try:
            with self._speech_worker, self._worker:
                if hasattr(self, "wake_listener"):
                    self.wake_listener.mute()

                self.interrupt()
        finally:
            if hasattr(self, "conversation"):
                self.conversation.llm.close()

    def remember(
        self, **changes: str | int | VoiceDetection | dict[str, VoiceSettings] | None
    ) -> None:
        self.preferences = replace(self.preferences, **changes)
        if self._preferences_path:
            try:
                self.preferences.save(self._preferences_path)
            except OSError as error:
                print(f"Settings applied, but could not save preferences. {error}")

    @property
    def models(self) -> list[str]:
        return list(self._installed.values())

    def refresh_models(self) -> list[str]:
        """Keep one menu entry per installed model, using Ollama's spelling."""
        names = self.conversation.llm.list_models()
        self._installed = {model_key(name): name for name in names}
        return self.models

    def _model_candidates(self) -> list[str]:
        override = os.getenv("OLLAMA_MODEL", "").strip()
        if override:
            return [self._installed.get(model_key(override), override)]

        saved = self.preferences.model
        if saved and model_key(saved) not in self._installed:
            print(f"Saved model {saved} is unavailable.")

        names = [saved, DEFAULT_MODEL]
        if len(self._installed) == 1:
            names.extend(self.models)

        keys = dict.fromkeys(model_key(name) for name in names if name)
        return [self._installed[key] for key in keys if key in self._installed]

    def _restore_model(self) -> None:
        """An explicit override is authoritative, even if discovery is unavailable."""
        llm = self.conversation.llm
        try:
            self.refresh_models()
        except _MODEL_ERRORS as error:
            print(f"Cannot list Ollama models. {error}")

        for name in self._model_candidates():
            try:
                llm.set_model(name)
                return
            except _MODEL_ERRORS as error:
                print(f"Cannot select {name}. {error}")

        if self.models:
            print("Choose a chat model with /model <name> from " + ", ".join(self.models))
        else:
            print("No models available. Check Ollama and retry with /model.")

    def change_selection(self, *, model: str = "", persona: str = "") -> Future[None]:
        """Interrupt now, then validate and persist the choice on the turn worker."""
        if bool(model) == bool(persona):
            raise ValueError("Choose one model or one persona.")

        self.interrupt()
        if model:
            return self._worker.submit(self._select_model, model)

        return self._worker.submit(self._select_persona, persona)

    def _select_model(self, name: str) -> None:
        llm = self.conversation.llm
        installed = self._installed.get(model_key(name))
        if not installed:
            raise ValueError(f"Model '{name}' is not installed.")

        if not llm.is_current_model(installed):
            llm.set_model(installed)

        self.remember(model=installed)

    def _select_persona(self, key: str) -> None:
        if key != self.persona:
            profile = PERSONAS[key]
            self._speech_worker.submit(
                self.speech_synthesizer.select_voice, self.voice_profile(key)
            ).result()
            self.conversation.system_prompt = system_prompt(key)
            self.persona = key
            if not self._stopped:
                self.wake_listener.set_persona(profile)

        self.remember(persona=key)

    def voice_profile(self, key: str) -> Persona:
        """Resolve local voice overrides without changing the persona or its wake phrase."""
        profile = PERSONAS[key]
        settings = (self.preferences.voices or {}).get(key)
        return settings.apply(profile) if settings else profile

    def preview_voice(
        self, speaker: SpeechSynthesizer, settings: VoiceSettings, text: str, stop: Event
    ) -> Future[None]:
        """Run the lab's private voice on the same worker as normal speech."""
        profile = settings.apply(PERSONAS[self.persona])

        def preview() -> None:
            speaker.select_voice(profile)
            speaker.speak(text, stop=stop)

        return self._speech_worker.submit(preview)

    def save_voice(self, settings: VoiceSettings) -> Future[None]:
        """Apply the voice on the speech worker before saving the selected persona's overrides."""
        key = self.persona
        profile = PERSONAS[key]

        def save() -> None:
            self.speech_synthesizer.select_voice(settings.apply(profile))
            voices = dict(self.preferences.voices or {})
            if settings == VoiceSettings.from_profile(profile):
                voices.pop(key, None)
            else:
                voices[key] = settings
            self.remember(voices=voices or None)

        return self._speech_worker.submit(save)

    def reset_chat(self) -> None:
        self.interrupt()
        self._worker.submit(self.conversation.reset).result()

    def turn_pending(self) -> bool:
        """Check the latest worker turn without waiting for generation or playback."""
        job = self.current_turn
        return job is not None and not job.done()

    def interrupt(self, *, mute: bool = False) -> None:
        """Cancel the turn and optionally prevent the listener submitting another one."""
        with self._submission:
            if mute:
                self.wake_listener.stop.set()
            self._cancelled.set()
            self.skip_audio()
        # A listener finishing a recording may need the submission lock to exit.
        if mute:
            self.mute()

    def skip_audio(self) -> None:
        self._audio_stop.set()

    def submit_text(self, text: str, *, background_audio: bool = False) -> Future[str]:
        return self._submit(
            lambda stop: self._reply(text, stop, background_audio=background_audio, typed=True)
        )

    def submit_voice(self, audio: np.ndarray, *, speech_confirmed: bool = False) -> Future[None]:
        return self._submit(lambda stop: self._voice_turn(audio, stop, speech_confirmed))

    def _wake_turn(self, audio: np.ndarray) -> Future[None] | None:
        if self.conversation.pending_command is not None:
            return None
        with self._submission:
            if not self._stopped and not self.wake_listener.stop.is_set():
                self._wake_job = self.submit_voice(audio, speech_confirmed=True)
                return self._wake_job

    def hands_free_turn_pending(self) -> bool:
        """Identify a hands-free turn even while the GUI still shows recording."""
        with self._submission:
            return self._wake_job is self.current_turn and self.turn_pending()

    def _submit(self, turn: Callable[[Event], _T]) -> Future[_T]:
        """Replace a turn atomically when the listener and interface submit together."""
        with self._submission:
            self.interrupt()
            self._cancelled = Event()
            job = self._worker.submit(turn, self._cancelled)
            self.current_turn = job
            return job

    def _voice_turn(self, audio: np.ndarray, stop: Event, speech_confirmed: bool) -> None:
        if stop.is_set():
            return

        try:
            self.output.cue("sent")
            if stop.is_set():
                return

            text = self._transcribe(audio, stop, speech_confirmed)
            if not text:
                return

            # Interrupt and publishing the transcript must agree on which came first.
            with self._submission:
                if stop.is_set():
                    return
                self.output.transcription(text)
            self._reply(text, stop)
        except Exception as error:  # noqa: BLE001
            # A failed background turn must leave text chat available.
            if not stop.is_set():
                self.output.error(f"Voice turn failed: {error}")

    def _transcribe(self, audio: np.ndarray, stop: Event, speech_confirmed: bool) -> str:
        with self.output.status(AssistantState.TRANSCRIBING):
            recognizer = self.speech_recognizer
            if stop.is_set():
                return ""

            # Wake and live capture already confirmed speech with Silero.
            text = recognizer.transcribe(
                self.audio_recorder.resample(audio), vad_filter=not speech_confirmed
            )

        if not text and not stop.is_set():
            duration = len(audio) / self.audio_recorder.sample_rate
            peak = abs(audio).max() if len(audio) else 0
            self.output.error(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")

        return text

    @cached_property
    def speech_recognizer(self) -> SpeechRecognizer:
        """Only the serial turn worker loads Whisper, on the first recording."""
        backend = whisper_backend()
        gpu = backend != "CPU"
        precision = "float16" if gpu else "int8"
        print(
            f"Whisper model: {TURBO_MODEL} | {backend} {precision} | {WHISPER_THREADS} CPU threads"
        )
        return SpeechRecognizer(
            cpu_threads=WHISPER_THREADS,
            device="cuda" if gpu else "cpu",
            compute_type=precision,
            cpu_fallback=gpu,
        )

    def _reply(
        self, text: str, stop: Event, *, background_audio: bool = False, typed: bool = False
    ) -> str:
        speech = None
        if self.tts_enabled and not stop.is_set():
            speech = SpeechStream(self.speech_synthesizer, self._speech_worker, output=self.output)
            self._audio_stop = speech.stop

        return Reply(
            conversation=self.conversation,
            question=text,
            typed=typed,
            assistant_name=PERSONAS[self.persona].name,
            stop=stop,
            speech=speech,
            background_audio=background_audio,
            output=self.output,
        ).run()

    @property
    def tts_enabled(self) -> bool:
        return self._tts_enabled

    @tts_enabled.setter
    def tts_enabled(self, enabled: bool) -> None:
        self._tts_enabled = enabled
        if not enabled:
            self.skip_audio()

    def _checked_device(
        self, devices: dict[int, str], query: str, saved_id: int | None = None
    ) -> int:
        device = find_microphone(devices, query, saved_id=saved_id)
        sd.check_input_settings(
            device=device, channels=1, dtype="float32", samplerate=self.audio_recorder.sample_rate
        )
        return device

    def prepare_microphone(self, devices: dict[int, str] | None = None) -> None:
        """Resolve the saved device only when a voice mode or the device list needs it."""
        mic = self.audio_recorder
        if mic.device is not None:
            return

        prefs = self.preferences
        if prefs.microphone_name or prefs.microphone is not None:
            name = prefs.microphone_name or str(prefs.microphone)
            saved_id = prefs.microphone if prefs.microphone_name else None
            try:
                if devices is None:
                    devices = input_devices()

                mic.device = self._checked_device(devices, name, saved_id)
                return
            except (sd.PortAudioError, ValueError, OSError, OverflowError) as error:
                print(f"Cannot restore microphone, using system default. {error}")

        mic.device = sd.default.device[0]

    def microphone(self, query: str) -> None:
        devices = input_devices()
        mic = self.audio_recorder
        if not query:
            if not devices:
                return

            self.prepare_microphone(devices)
            return

        device = self._checked_device(devices, query)
        listener = self.wake_listener
        resume = listener.active and mic.device != device
        if resume:
            listener.mute()

        mic.device = device
        if resume:
            listener.start()

        self.remember(microphone=device, microphone_name=devices[device])
        print(f"Selected: Mic {device} — {devices[device]}")

    def start_wake(self) -> None:
        self.prepare_microphone()
        self.tts_enabled = True
        self.wake_listener.start(live=False)

    def start_live(self) -> None:
        self.prepare_microphone()
        self.tts_enabled = True
        self.wake_listener.start(live=True)

    def mute(self) -> None:
        self.wake_listener.mute()

    def push_to_talk(self, capture: Callable[[], None]) -> None:
        """Pause the hands-free listener for an exclusive manual session."""
        self.prepare_microphone()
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
