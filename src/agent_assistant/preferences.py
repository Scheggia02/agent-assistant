"""Local overrides only. Unset preferences follow the project defaults."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_assistant.config import PERSONAS

PREFERENCES_PATH = Path(__file__).resolve().parents[2] / "data" / "preferences.json"


@dataclass
class Preferences:
    model: str | None = None
    thinking: bool | None = None
    persona: str | None = None
    tts_enabled: bool | None = None
    overlay_x: int | None = None
    overlay_y: int | None = None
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
        x, y = data.get("overlay_x"), data.get("overlay_y")
        if type(x) is int and type(y) is int and max(abs(x), abs(y)) < 1_000_000:
            prefs.overlay_x, prefs.overlay_y = x, y
        # Earlier versions saved independent manual and wake IDs.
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
