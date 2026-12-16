import re
from pathlib import Path

import emoji
import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro
from piper_tts import PiperVoice, SynthesisConfig
from scipy.signal import butter, sosfilt

from agent_assistant.config import TTS_ENGINE, TTS_SPEED, TTS_VOICE

class PiperEngine:
    @staticmethod
    def load(path: str):
        if not path.is_file() or not path.with_suffix(".onnx.json").is_file():
            raise FileNotFoundError(
                f"Missing Piper model or config for {path}. See README.md."
            )
        return PiperVoice.load(path)

    @staticmethod
    def render(text: str, sample_rate, length_scale):
        settings = SynthesisConfig(
            length_scale=length_scale / self.speed,
            sentence_silence=0.25,
        )
        chunks = [
            c.audio_float_array
            for c in self.model.synthesize(text, syn_config=settings)
        ]
        if not chunks:
            return np.empty(0, dtype=np.float32), sample_rate

        # Match the JARVIS example's 9.5 kHz roll-off and active speech level.
        audio = np.concatenate(chunks)
        if rate > 19000:
            audio = sosfilt(butter(2, 9500, fs=sample_rate, output="sos"), audio)
        active = audio[np.abs(audio) > 350 / 32768]

        if active.size:
            audio *= np.clip(0.1 / np.sqrt(np.mean(active**2)), 0.5, 2.5)
        limit = 30000 / 32768

        if audio.size and np.max(np.abs(audio)) > limit:
            audio = limit * np.tanh(audio / limit)

        return audio.astype(np.float32, copy=False), rate


class KokoroEngine:
    pass
    

class SpeechSynthesizer:
    """Load one engine on first use and keep it warm across turns."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        engine=TTS_ENGINE,
        voice=TTS_VOICE,
        speed=TTS_SPEED,
    ):
        if engine not in {"piper", "kokoro"}:
            raise ValueError("TTS_ENGINE must be piper or kokoro")
        if not 0.5 <= speed <= 2:
            raise ValueError("TTS_SPEED must be between 0.5 and 2.0")
        self.engine = engine
        self.voice = voice
        self.speed = speed
        self.model_dir = model_dir or Path("models") / engine
        self.model: Kokoro | PiperVoice | None = None

        #Load engine on startup


    def speak(self, text: str) -> None:
        # Leave the displayed reply and conversation history untouched.
        text = " ".join(emoji.replace_emoji(text, replace=" ").split())
        text = re.sub(r" +([,.;:!?])", r"\1", text)
        if not text:
            return

        render = self._piper if self.engine == "piper" else self._kokoro
        samples, rate = render(text)
        if samples.size:
            sd.play(samples, samplerate=rate, blocking=True)

    def _piper(self, text):
        if self.model is None:
            name = self.voice or "en_GB-jarvis-high"
            path = self.model_dir / f"{name}.onnx"
            if not path.is_file() or not path.with_suffix(".onnx.json").is_file():
                raise FileNotFoundError(
                    f"Missing Piper model or config for {path}. See README.md."
                )
            self.model = PiperVoice.load(path)

        rate = self.model.config.sample_rate
        settings = SynthesisConfig(
            length_scale=self.model.config.length_scale / self.speed,
            sentence_silence=0.25,
        )
        chunks = [
            c.audio_float_array
            for c in self.model.synthesize(text, syn_config=settings)
        ]
        if not chunks:
            return np.empty(0, dtype=np.float32), rate

        # Match the JARVIS example's 9.5 kHz roll-off and active speech level.
        audio = np.concatenate(chunks)
        if rate > 19000:
            audio = sosfilt(butter(2, 9500, fs=rate, output="sos"), audio)
        active = audio[np.abs(audio) > 350 / 32768]
        if active.size:
            audio *= np.clip(0.1 / np.sqrt(np.mean(active**2)), 0.5, 2.5)
        limit = 30000 / 32768
        if audio.size and np.max(np.abs(audio)) > limit:
            audio = limit * np.tanh(audio / limit)
        return audio.astype(np.float32, copy=False), rate

    def _kokoro(self, text):
        if self.model is None:
            model = self.model_dir / "kokoro-v1.0.onnx"
            voices = self.model_dir / "voices-v1.0.bin"
            for path in (model, voices):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing {path}. See Kokoro setup in README.md."
                    )
            self.model = Kokoro(str(model), str(voices))

        voice = self.voice or "bm_lewis"
        lang = "en-us" if voice.startswith("a") else "en-gb"
        return self.model.create(text, voice=voice, lang=lang, speed=self.speed)
