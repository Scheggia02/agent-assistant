import re
from pathlib import Path
from threading import Event

import emoji
import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro
from piper_tts import PiperVoice, SynthesisConfig
from scipy.signal import butter, sosfilt

from agent_assistant.audio_config import MODEL_ROOT, PCM16_SCALE
from agent_assistant.config import TTS_ENGINE, TTS_SPEED, TTS_VOICE, Persona
from agent_assistant.personas.jarvis import TTS_EFFECT
from agent_assistant.playback_reference import PlaybackReference
from agent_assistant.pocket import PocketEngine, voice_file
from agent_assistant.reply_playback import ReplyPlayback
from agent_assistant.voice_effects import EFFECTS, apply_effect

MIN_SPEED = 0.5
MAX_SPEED = 2.0

PIPER_VOICE = "en_GB-jarvis-high"
PIPER_PAUSE_SECONDS = 0.25
PIPER_LOWPASS_HZ = 9500
PIPER_FILTER_ORDER = 2
PIPER_ACTIVE_LEVEL = 350 / PCM16_SCALE
PIPER_TARGET_RMS = 0.1
PIPER_GAIN_RANGE = (0.5, 2.5)
PIPER_PEAK_LIMIT = 30000 / PCM16_SCALE

KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
KOKORO_VOICE = "bm_lewis"
QUESTION_SPEEDUP = 0.05
EXCLAMATION_SPEEDUP = 0.07
SHORT_REPLY_WORDS = 5
SHORT_REPLY_SLOWDOWN = 0.04


def _model_files(directory, engine, voice):
    """Check assets before switching voices or loading a model."""
    if engine == "pocket":
        return (voice_file(directory, voice),)
    if engine == "piper":
        name = voice or PIPER_VOICE
        files = (f"{name}.onnx", f"{name}.onnx.json")
    elif engine == "kokoro":
        files = KOKORO_FILES
    else:
        raise ValueError("TTS_ENGINE must be pocket, piper or kokoro")
    paths = tuple(directory / name for name in files)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See README.md.")
    return paths




class SpeechSynthesizer:
    """Load one engine on first use and keep it warm across turns."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        engine=TTS_ENGINE,
        voice=None,
        effect=TTS_EFFECT,
        speed=TTS_SPEED,
    ):
        if engine not in {"pocket", "piper", "kokoro"}:
            raise ValueError("TTS_ENGINE must be pocket, piper or kokoro")
        if not MIN_SPEED <= speed <= MAX_SPEED:
            raise ValueError(f"TTS_SPEED must be between {MIN_SPEED} and {MAX_SPEED}")
        self.engine = engine
        if effect not in EFFECTS:
            raise ValueError("TTS_EFFECT must be A, B, C, D or E")
        self.effect = effect
        if voice is None:
            voice = TTS_VOICE if engine == TTS_ENGINE else ""
        self.voice = voice
        self.speed = speed
        self.model_dir = model_dir or MODEL_ROOT / engine
        self.model: Kokoro | PiperVoice | PocketEngine | None = None

        self.playback = PlaybackReference()
        self._blend = ()
        self._style = None
        self.pre_load_engine()

    def pre_load_engine(self):
        if self.model is not None:
            return # Model already pre-loaded
        
        if self.engine == "piper":
            model, _ = _model_files(self.model_dir, "piper", self.voice)
            self.model = PiperVoice.load(model)

        elif self.engine == "kokoro":
            model, voices = _model_files(self.model_dir, "kokoro", self.voice)
            self.model = Kokoro(str(model), str(voices))

        elif self.engine == "pocket":
            self.model = PocketEngine(self.model_dir, self.voice)
        

    def select_voice(self, profile: Persona) -> None:
        """Keep the live echo reference and reuse Kokoro across voice changes."""
        directory = MODEL_ROOT / profile.engine
        _model_files(directory, profile.engine, profile.voice)
        voice_changed = self.voice != profile.voice and profile.engine != "kokoro"
        if (
            self.engine != profile.engine
            or self.model_dir != directory
            or voice_changed
        ):
            self.model = None
        self._blend = profile.blend
        self._style = None
        self.model_dir = directory
        self.engine, self.voice, self.speed = (
            profile.engine,
            profile.voice,
            profile.speed,
        )
        self.pre_load_engine()

    def render(self, text: str) -> tuple[np.ndarray, int] | None:
        # Leave the displayed reply and conversation history untouched.
        text = emoji.replace_emoji(text, replace=" ").replace("*", " ")
        text = " ".join(text.split())
        text = re.sub(r" +([,.;:!?])", r"\1", text)
        if not text:
            return None

        render = {"piper": self._piper, "kokoro": self._kokoro, "pocket": self._pocket}[
            self.engine
        ]
        return render(text)

    def speak(self, text: str, *, stop: Event | None = None) -> None:
        """Play a standalone utterance, e.g. a voice preview."""
        if stop is not None and stop.is_set():
            return
        audio = self.render(text)
        if audio is None or not audio[0].size:
            return
        samples, rate = audio
        if stop is None:
            sd.play(samples, samplerate=rate, blocking=True)
        else:
            output = ReplyPlayback(self.playback, stop)
            try:
                output.enqueue(samples, rate)
            finally:
                output.close()

    def _pocket(self, text):
        self.pre_load_engine()
        samples, rate = self.model.render(text, self.speed)
        return apply_effect(samples, rate, self.effect), rate

    def _piper(self, text):
        self.pre_load_engine()
        
        rate = self.model.config.sample_rate
        settings = SynthesisConfig(
            length_scale=self.model.config.length_scale / self.speed,
            sentence_silence=PIPER_PAUSE_SECONDS,
        )
        chunks = [
            c.audio_float_array
            for c in self.model.synthesize(text, syn_config=settings)
        ]
        if not chunks:
            return np.empty(0, dtype=np.float32), rate

        audio = np.concatenate(chunks)
        if rate > 2 * PIPER_LOWPASS_HZ:
            lowpass = butter(
                PIPER_FILTER_ORDER, PIPER_LOWPASS_HZ, fs=rate, output="sos"
            )
            audio = sosfilt(lowpass, audio)
        active = audio[np.abs(audio) > PIPER_ACTIVE_LEVEL]
        if active.size:
            gain = PIPER_TARGET_RMS / np.sqrt(np.mean(active**2))
            audio *= np.clip(gain, *PIPER_GAIN_RANGE)
        if audio.size and np.max(np.abs(audio)) > PIPER_PEAK_LIMIT:
            audio = PIPER_PEAK_LIMIT * np.tanh(audio / PIPER_PEAK_LIMIT)
        return audio.astype(np.float32, copy=False), rate

    def _kokoro(self, text):
        self.pre_load_engine()

        voice = self.voice or KOKORO_VOICE
        lang = "en-us" if voice.startswith("a") else "en-gb"
        speed = self.speed
        if self._blend:
            if self._style is None:
                self._style = sum(
                    self.model.get_voice_style(name) * weight
                    for name, weight in self._blend
                )
            voice = self._style
            # Light pacing changes per streamed sentence, without spoken tags.
            if text.endswith("?"):
                speed += QUESTION_SPEEDUP
            elif text.endswith("!"):
                speed += EXCLAMATION_SPEEDUP
            elif len(text.split()) <= SHORT_REPLY_WORDS:
                speed -= SHORT_REPLY_SLOWDOWN
        return self.model.create(text, voice=voice, lang=lang, speed=speed)
