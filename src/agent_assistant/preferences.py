"""Local overrides only. Unset preferences follow the project defaults."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_assistant.audio.config import (
    FRAME_MS,
    SILENCE_RANGE_MS,
    WAIT_RANGE_MS,
    VoiceDetectionData,
)
from agent_assistant.config import PERSONAS
from agent_assistant.speech.voices import VoiceSettings, installed_voices

PREFERENCES_PATH = Path(__file__).resolve().parents[2] / "data" / "preferences.json"


@dataclass
class Preferences:
    model: str | None = None
    thinking: bool | None = None
    persona: str | None = None
    tts_enabled: bool | None = None
    volume: int | None = None
    detection: VoiceDetectionData | None = None
    voices: dict[str, VoiceSettings] | None = None
    microphone: int | None = None
    microphone_name: str | None = None

    @classmethod
    def load(cls, path: Path) -> "Preferences":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
        except FileNotFoundError:
            return cls()
        except (OSError, TypeError, ValueError) as error:
            print(f"Cannot read preferences, using defaults. {error}")
            return cls()

        prefs = cls()
        model = data.get("model")
        if isinstance(model, str) and model.strip():
            prefs.model = model.strip()

        persona = data.get("persona")
        if isinstance(persona, str) and persona in PERSONAS:
            prefs.persona = persona

        for key in ("thinking", "tts_enabled"):
            if isinstance(data.get(key), bool):
                setattr(prefs, key, data[key])

        volume = data.get("volume")
        if type(volume) is int and 0 <= volume <= 100:
            prefs.volume = volume

        voices = data.get("voices")
        if isinstance(voices, dict) and voices:
            installed = installed_voices()
            overrides = {}
            for key, raw in voices.items():
                if key not in PERSONAS or not isinstance(raw, dict):
                    continue
                try:
                    settings = VoiceSettings(**raw)
                except (TypeError, ValueError):
                    continue
                if all(name in installed[settings.engine] for name in settings.weights):
                    overrides[key] = settings
            prefs.voices = overrides or None

        detection = data.get("detection")
        if isinstance(detection, dict):
            values = {}
            for key, limits, step in (
                ("speech_sensitivity", (0, 100), 1),
                ("wake_sensitivity", (0, 100), 1),
                ("silence_ms", SILENCE_RANGE_MS, FRAME_MS),
                ("wait_ms", WAIT_RANGE_MS, FRAME_MS),
            ):
                value = detection.get(key)
                if type(value) is int and limits[0] <= value <= limits[1] and value % step == 0:
                    values[key] = value
            if values:
                prefs.detection = VoiceDetectionData(**values)

        # Older versions kept a separate wake microphone.
        for key in ("microphone", "wake_microphone"):
            device = data.get(key)
            if type(device) is int and device >= 0:
                prefs.microphone = device
                break

        name = data.get("microphone_name")
        if isinstance(name, str) and name.strip():
            prefs.microphone_name = name

        return prefs

    def save(self, path: Path) -> None:
        data = {k: v for k, v in asdict(self).items() if v is not None}
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the temporary file on the same filesystem for atomic replacement.
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
