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

from agent_assistant.audio.config import SPEECH_HZ, WHISPER_THREADS, VoiceDetectionData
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
        self._preferences_path = preferences_path
        self.preferences = Preferences.load(preferences_path) if preferences_path else Preferences()
        self.persona = self.preferences.persona or DEFAULT_PERSONA
        saved_speech = self.preferences.tts_enabled
        self._tts_enabled = DEFAULT_TTS_ENABLED if saved_speech is None else saved_speech
        self._installed_models: dict[str, str] = {}

        # UI and listener threads can submit at the same time. A hands-free submission
        # calls submit_voice while holding this lock, so it must be reentrant.
        self._submission_lock = RLock()
        self.current_turn: Future | None = None
        self._hands_free_turn: Future[None] | None = None
        self._stopped = False

        # Turn is a complete conversational interaction between user and assistant
        # Skipping speech leaves the text reply running. Cancelling a turn stops both.
        self._turn_cancelled = Event()
        self._playback_stop = Event()

        # Only one turn may update conversation history at a time.
        self._turn_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")
        # Serialize rendering and voice changes, even after the console returns.
        self._speech_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech")

    def start(self) -> None:
        """Inspect the chat model and wire audio without opening devices or loading weights."""
        self._start_conversation()
        self._configure_voice()

    def _start_conversation(self) -> None:
        llm = OllamaClient(model="", host=OLLAMA_HOST)
        self.conversation = Conversation(
            llm=llm, system_prompt=system_prompt(self.persona), output=self.output
        )
        self._select_startup_model()

        thinking = self.preferences.thinking
        if thinking is not None:
            llm.set_thinking_enabled(thinking)
            if thinking and not llm.supports_thinking:
                print("Thinking requested but unavailable on this model.")

        print(f"Ollama model: {llm.model or 'none selected'} | Host: {OLLAMA_HOST}")

    def _configure_voice(self) -> None:
        self.audio_recorder = AudioRecorder()
        self.speech_synthesizer = SpeechSynthesizer()
        if self.preferences.volume is not None:
            self.speech_synthesizer.playback.volume = self.preferences.volume

        self.speech_synthesizer.select_voice(self.voice_profile(self.persona))
        self.wake_listener = WakeListener(
            send=self._submit_user_spoken_recording,
            interrupt=self.interrupt,
            recorder=self.audio_recorder,
            playback=self.speech_synthesizer.playback,
            stop_playback_audio=self.skip_audio,
            detection=self.preferences.detection,
            cue=self.output.cue,
            report_error=self.output.error,
            turn_pending=self._live_input_blocked,
        )
        self.wake_listener.set_persona(PERSONAS[self.persona])

    def stop(self) -> None:
        """Stop capture and drain both workers before closing Ollama, even on partial startup."""
        if self._stopped:
            return

        self._stopped = True
        try:
            # Exit in reverse order. A finishing turn can still queue speech.
            with self._speech_worker, self._turn_worker:
                if hasattr(self, "wake_listener"):
                    self.wake_listener.mute()

                self.interrupt()
        finally:
            if hasattr(self, "conversation"):
                self.conversation.llm.close()

    def remember(
        self, **changes: str | int | VoiceDetectionData | dict[str, VoiceSettings] | None
    ) -> None:
        self.preferences = replace(self.preferences, **changes)
        if self._preferences_path:
            try:
                self.preferences.save(self._preferences_path)
            except OSError as error:
                print(f"Settings applied, but could not save preferences. {error}")

    @property
    def models(self) -> list[str]:
        return list(self._installed_models.values())

    def refresh_models(self) -> list[str]:
        """Keep one menu entry per installed model, using Ollama's spelling."""
        names = self.conversation.llm.list_models()
        self._installed_models = {model_key(name): name for name in names}
        return self.models

    def _startup_model_candidates(self) -> list[str]:
        override = os.getenv("OLLAMA_MODEL", "").strip()
        if override:
            return [self._installed_models.get(model_key(override), override)]

        saved = self.preferences.model
        if saved and model_key(saved) not in self._installed_models:
            print(f"Saved model {saved} is unavailable.")

        # A single installed model is unambiguous. With several, let the user
        # choose if neither the saved model nor the configured default is available.
        names = [saved, DEFAULT_MODEL]
        if len(self._installed_models) == 1:
            names.extend(self.models)

        # Deduplicate aliases such as "model" and "model:latest" in priority order.
        keys = dict.fromkeys(model_key(name) for name in names if name)
        return [self._installed_models[key] for key in keys if key in self._installed_models]

    def _select_startup_model(self) -> None:
        """An explicit override is authoritative, even if discovery is unavailable."""
        llm = self.conversation.llm
        try:
            self.refresh_models()
        except _MODEL_ERRORS as error:
            print(f"Cannot list Ollama models. {error}")

        for name in self._startup_model_candidates():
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
            return self._turn_worker.submit(self._select_model, model)

        return self._turn_worker.submit(self._select_persona, persona)

    def _select_model(self, name: str) -> None:
        llm = self.conversation.llm
        installed_name = self._installed_models.get(model_key(name))
        if not installed_name:
            raise ValueError(f"Model '{name}' is not installed.")

        if not llm.is_current_model(installed_name):
            llm.set_model(installed_name)

        self.remember(model=installed_name)

    def _select_persona(self, persona_key: str) -> None:
        if persona_key != self.persona:
            profile = PERSONAS[persona_key]
            # A missing voice can fail to load. Keep the old prompt and wake phrase
            # until the speech worker has accepted the new voice.
            self._speech_worker.submit(
                self.speech_synthesizer.select_voice, self.voice_profile(persona_key)
            ).result()
            self.conversation.system_prompt = system_prompt(persona_key)
            self.persona = persona_key
            if not self._stopped:
                self.wake_listener.set_persona(profile)

        self.remember(persona=persona_key)

    def voice_profile(self, persona_key: str) -> Persona:
        """Resolve local voice overrides without changing the persona or its wake phrase."""
        profile = PERSONAS[persona_key]
        settings = (self.preferences.voices or {}).get(persona_key)
        return settings.apply(profile) if settings else profile

    def submit_speech_task(self, task: Callable[[], None]) -> Future[None]:
        """Serialize previews and settings changes with reply playback on the same engine."""
        return self._speech_worker.submit(task)

    def save_voice(self, settings: VoiceSettings) -> Future[None]:
        """Apply the voice on the speech worker before saving the selected persona's overrides."""
        persona_key = self.persona
        profile = PERSONAS[persona_key]

        def apply_and_save() -> None:
            self.speech_synthesizer.select_voice(settings.apply(profile))
            voices = dict(self.preferences.voices or {})
            # Reset removes the override so future persona defaults still take effect.
            if settings == VoiceSettings.from_profile(profile):
                voices.pop(persona_key, None)
            else:
                voices[persona_key] = settings
            self.remember(voices=voices or None)

        return self.submit_speech_task(apply_and_save)

    def reset_chat(self) -> None:
        self.interrupt()
        self._turn_worker.submit(self.conversation.reset).result()

    def turn_pending(self) -> bool:
        """Check the latest worker turn without waiting for generation or playback."""
        turn = self.current_turn
        return turn is not None and not turn.done()

    def _live_input_blocked(self) -> bool:
        """Report pending work to Live so it can distinguish playback from waiting."""
        return self.turn_pending() or self.conversation.pending_user_command is not None

    def interrupt(self, *, mute: bool = False) -> None:
        """Cancel the turn and optionally prevent the listener submitting another one."""
        with self._submission_lock:
            if mute:
                self.wake_listener.stop_requested.set()
            self._turn_cancelled.set()
            self.skip_audio()
        # Join outside the lock. A listener finishing a recording needs this
        # same lock to see the mute request and discard the recording.
        if mute:
            self.mute()

    def skip_audio(self) -> None:
        self._playback_stop.set()

    def submit_text(self, text: str, *, background_audio: bool = False) -> Future[str]:
        """Queue a typed prompt. The CLI can accept more input while speech plays."""
        return self._queue_turn(
            lambda cancelled: self._generate_reply(
                text, cancelled, background_audio=background_audio, typed=True
            )
        )

    def submit_voice(self, audio: np.ndarray, *, speech_confirmed: bool = False) -> Future[None]:
        """Queue 16kHz microphone samples for transcription and reply."""
        return self._queue_turn(
            lambda cancelled: self._process_voice_request(audio, cancelled, speech_confirmed)
        )

    def _submit_user_spoken_recording(self, audio: np.ndarray) -> Future[None] | None:
        # A spoken request must never replace a pending approval.
        if self.conversation.pending_user_command is not None:
            return None

        # Mute may have arrived after the final frame but before this callback.
        with self._submission_lock:
            if self._stopped or self.wake_listener.stop_requested.is_set():
                return None
            self._hands_free_turn = self.submit_voice(audio, speech_confirmed=True)
            return self._hands_free_turn

    def hands_free_turn_pending(self) -> bool:
        """Identify a hands-free turn even while the GUI still shows recording."""
        with self._submission_lock:
            return self._hands_free_turn is self.current_turn and self.turn_pending()

    def _queue_turn(self, turn: Callable[[Event], _T]) -> Future[_T]:
        """Replace a turn atomically when the listener and interface submit together."""
        with self._submission_lock:
            self.interrupt()
            # The previous worker may still be unwinding. Clearing its event
            # would let cancelled work publish a late transcript or answer.
            self._turn_cancelled = Event()
            queued_turn = self._turn_worker.submit(turn, self._turn_cancelled)
            self.current_turn = queued_turn
            return queued_turn

    def _process_voice_request(
        self, audio: np.ndarray, cancelled: Event, speech_confirmed: bool
    ) -> None:
        if cancelled.is_set():
            return

        try:
            self.output.cue("sent")
            if cancelled.is_set():
                return

            transcript = self._transcribe_recording(audio, cancelled, speech_confirmed)
            if not transcript:
                return

            # Share the lock with Stop so a cancelled transcript cannot reach the UI.
            with self._submission_lock:
                if cancelled.is_set():
                    return
                self.output.transcription(transcript)
            self._generate_reply(transcript, cancelled)
        except Exception as error:  # noqa: BLE001
            # A failed background turn must leave text chat available.
            if not cancelled.is_set():
                self.output.error(f"Voice turn failed: {error}")

    def _transcribe_recording(
        self, audio: np.ndarray, cancelled: Event, speech_confirmed: bool
    ) -> str:
        with self.output.status(AssistantState.TRANSCRIBING):
            recognizer = self.speech_recognizer
            # Loading Whisper for the first time can outlast a cancelled request.
            if cancelled.is_set():
                return ""

            # Wake and live capture already confirmed speech with Silero.
            # Audio needs to be at 16 kHz
            transcript = recognizer.transcribe(audio, vad_filter=not speech_confirmed)

        if not transcript and not cancelled.is_set():
            duration = len(audio) / SPEECH_HZ
            peak = abs(audio).max() if len(audio) else 0
            self.output.error(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")

        return transcript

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

    def _generate_reply(
        self, text: str, cancelled: Event, *, background_audio: bool = False, typed: bool = False
    ) -> str:
        """Typed prompts and transcripts share one history and one reply pipeline."""
        speech = None
        if self.tts_enabled and not cancelled.is_set():
            speech = SpeechStream(self.speech_synthesizer, self._speech_worker, output=self.output)
            self._playback_stop = speech.stop

        return Reply(
            conversation=self.conversation,
            question=text,
            typed=typed,
            assistant_name=PERSONAS[self.persona].name,
            stop=cancelled,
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

    def _validate_microphone(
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
        # Device IDs can change after a reboot. Prefer the name and use the saved
        # ID only to distinguish devices with identical names.
        if prefs.microphone_name or prefs.microphone is not None:
            name = prefs.microphone_name or str(prefs.microphone)
            saved_id = prefs.microphone if prefs.microphone_name else None
            try:
                if devices is None:
                    devices = input_devices()

                mic.device = self._validate_microphone(devices, name, saved_id)
                return
            except (sd.PortAudioError, ValueError, OSError, OverflowError) as error:
                print(f"Cannot restore microphone, using system default. {error}")

        mic.device = sd.default.device[0]

    def microphone(self, query: str) -> None:
        """Validate a new device before releasing a working microphone."""
        devices = input_devices()
        mic = self.audio_recorder
        if not query:
            if not devices:
                return

            self.prepare_microphone(devices)
            return

        device = self._validate_microphone(devices, query)
        listener = self.wake_listener
        restart_listener = listener.active and mic.device != device
        if restart_listener:
            listener.mute()

        mic.device = device
        if restart_listener:
            listener.start()

        self.remember(microphone=device, microphone_name=devices[device])
        print(f"Selected: Mic {device} — {devices[device]}")

    def start_wake(self) -> None:
        self.prepare_microphone()
        self.wake_listener.start(live=False)

    def start_live(self) -> None:
        self.prepare_microphone()
        self.wake_listener.start(live=True)

    def mute(self) -> None:
        self.wake_listener.mute()

    def push_to_talk(self, capture: Callable[[], None]) -> None:
        """Pause the hands-free listener for an exclusive manual session."""
        self.prepare_microphone()
        mic = self.audio_recorder
        resume_hands_free = self.wake_listener.active
        self.mute()
        try:
            self.interrupt()
            print(f"Push-to-talk mic {mic.device}. Use /mic to switch.")
            capture()
        finally:
            if resume_hands_free:
                self.wake_listener.start()
