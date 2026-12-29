from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, cast

import numpy as np
import sounddevice as sd

from agent_assistant.audio.config import MODEL_ROOT
from agent_assistant.audio.playback import ReplyPlayback
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.config import DEFAULT_PERSONA, PERSONAS
from agent_assistant.personas.persona import Persona
from agent_assistant.speech.effects import EFFECTS, apply_effect
from agent_assistant.speech.pocket import PocketEngine
from agent_assistant.speech.text import speech_text

if TYPE_CHECKING:
    from kokoro_onnx import Kokoro

DEFAULT_PROFILE = PERSONAS[DEFAULT_PERSONA]
MIN_SPEED = 0.5
MAX_SPEED = 2.0

KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
KOKORO_VOICE = "bm_lewis"
QUESTION_SPEEDUP = 0.05
EXCLAMATION_SPEEDUP = 0.07
SHORT_REPLY_WORDS = 5
SHORT_REPLY_SLOWDOWN = 0.04


def _load_engine(directory: Path, engine: str, voice: str) -> PocketEngine | Kokoro:
    if engine == "pocket":
        return PocketEngine(directory, voice)

    from kokoro_onnx import Kokoro

    model, voices = (directory / name for name in KOKORO_FILES)
    for path in (model, voices):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See README.md.")

    return Kokoro(str(model), str(voices))


class SpeechSynthesizer:
    """Load the engine on the first speakable sentence and reuse it across turns."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        engine: str = DEFAULT_PROFILE.engine,
        voice: str | None = None,
        effect: str | None = None,
        speed: float | None = None,
    ) -> None:
        if speed is None:
            speed = DEFAULT_PROFILE.speed if engine == DEFAULT_PROFILE.engine else 1.0
        if not MIN_SPEED <= speed <= MAX_SPEED:
            raise ValueError(f"TTS_SPEED must be between {MIN_SPEED} and {MAX_SPEED}")

        if engine not in ("pocket", "kokoro"):
            raise ValueError("TTS_ENGINE must be pocket or kokoro")

        self.engine = engine
        if effect is None:
            effect = DEFAULT_PROFILE.effect if engine == DEFAULT_PROFILE.engine else "A"
        if effect not in EFFECTS:
            raise ValueError(f"Unknown voice effect {effect}")

        self.effect = effect
        self.intensity = 100
        if voice is None:
            voice = DEFAULT_PROFILE.voice if engine == DEFAULT_PROFILE.engine else ""

        self.voice = voice
        self.speed = speed
        self.model_dir = model_dir or MODEL_ROOT / engine
        self.model: PocketEngine | Kokoro | None = None

        self.playback = PlaybackReference()
        self._blend = ()
        self._style = None

    def _get_model(self) -> PocketEngine | Kokoro:
        """The speech worker serializes loading, rendering and voice changes."""
        if self.model is None:
            self.model = _load_engine(self.model_dir, self.engine, self.voice)

        return self.model

    def select_voice(self, profile: Persona) -> None:
        """Keep the live echo reference and reuse Kokoro across voice changes."""
        if profile.effect not in EFFECTS:
            raise ValueError(f"Unknown voice effect {profile.effect}")
        directory = MODEL_ROOT / profile.engine
        voice_changed = self.voice != profile.voice and profile.engine != "kokoro"
        if self.model is not None and (
            self.engine != profile.engine or self.model_dir != directory or voice_changed
        ):
            # Only replace the current engine after a successful load.
            self.model = _load_engine(directory, profile.engine, profile.voice)

        self.effect = profile.effect
        self.intensity = profile.intensity
        self._blend = profile.blend
        self._style = None
        self.model_dir = directory
        self.engine, self.voice, self.speed = (
            profile.engine,
            profile.voice,
            profile.speed,
        )

    def render(self, text: str) -> tuple[np.ndarray, int] | None:
        # Leave the displayed reply and conversation history untouched.
        text = speech_text(text)
        if not text:
            return None

        samples, rate = self._pocket(text) if self.engine == "pocket" else self._kokoro(text)
        return apply_effect(samples, rate, self.effect, self.intensity), rate

    def speak(self, text: str, *, stop: Event | None = None) -> None:
        """Play a standalone utterance, e.g. a voice preview."""
        if stop is not None and stop.is_set():
            return

        audio = self.render(text)
        if audio is None or not audio[0].size:
            return

        samples, rate = audio
        if stop is None:
            if self.playback.volume != 100:
                samples = samples * self.playback.gain
            sd.play(samples, samplerate=rate, blocking=True)
        else:
            output = ReplyPlayback(self.playback, stop)
            try:
                output.enqueue(samples, rate)
            finally:
                output.close()

    def pocket_parts(self, sentence: str) -> Iterator[tuple[np.ndarray, int]]:
        text = speech_text(sentence)
        if not text:
            return

        model = cast(PocketEngine, self._get_model())
        for part in model.parts(text):
            samples, rate = model.render_part(part, self.speed)
            yield apply_effect(samples, rate, self.effect, self.intensity), rate

    def _pocket(self, text):
        return cast(PocketEngine, self._get_model()).render(text, self.speed)

    def _kokoro(self, text: str):
        model = cast("Kokoro", self._get_model())
        voice = self.voice or KOKORO_VOICE
        lang = "en-us" if voice.startswith("a") else "en-gb"
        speed = self.speed
        if self._blend:
            if self._style is None:
                self._style = np.asarray(
                    sum(model.get_voice_style(name) * weight for name, weight in self._blend)
                )

            voice = self._style
            # Light pacing changes per streamed sentence, without spoken tags.
            if text.endswith("?"):
                speed += QUESTION_SPEEDUP
            elif text.endswith("!"):
                speed += EXCLAMATION_SPEEDUP
            elif len(text.split()) <= SHORT_REPLY_WORDS:
                speed -= SHORT_REPLY_SLOWDOWN

        speed = min(MAX_SPEED, max(MIN_SPEED, speed))
        return model.create(text, voice=voice, lang=lang, speed=speed)
