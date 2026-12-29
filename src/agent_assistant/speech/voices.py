"""Local voice choices and per-persona speech overrides."""

from dataclasses import dataclass, replace
from zipfile import BadZipFile, ZipFile

from agent_assistant.audio.config import MODEL_ROOT
from agent_assistant.personas.persona import Persona
from agent_assistant.speech.effects import EFFECTS
from agent_assistant.speech.synthesizer import KOKORO_FILES, MAX_SPEED, MIN_SPEED


def installed_voices() -> dict[str, list[str]]:
    """Read the English voice names without loading a synthesis model."""
    folder = MODEL_ROOT / "kokoro"
    kokoro = []
    if all((folder / name).is_file() for name in KOKORO_FILES):
        try:
            with ZipFile(folder / KOKORO_FILES[1]) as archive:
                kokoro = sorted(
                    name.removesuffix(".npy")
                    for name in archive.namelist()
                    if name.startswith(("af_", "am_", "bf_", "bm_")) and name.endswith(".npy")
                )
        except (BadZipFile, OSError):
            pass
    pocket = MODEL_ROOT / "pocket" / "embeddings"
    return {"kokoro": kokoro, "pocket": sorted(p.stem for p in pocket.glob("*.safetensors"))}


@dataclass(frozen=True)
class VoiceSettings:
    """Relative weights are normalized only when applying a blend."""

    engine: str
    weights: dict[str, int]
    speed: float
    effect: str
    intensity: int

    def __post_init__(self) -> None:
        if self.engine not in ("kokoro", "pocket") or self.effect not in EFFECTS:
            raise ValueError("Invalid voice engine or effect")
        if type(self.speed) not in (float, int) or not MIN_SPEED <= self.speed <= MAX_SPEED:
            raise ValueError("Invalid speech speed")
        if type(self.intensity) is not int or not 0 <= self.intensity <= 100:
            raise ValueError("Invalid effect intensity")
        limit = 3 if self.engine == "kokoro" else 1
        if not isinstance(self.weights, dict) or not 1 <= len(self.weights) <= limit:
            raise ValueError("Choose a voice")
        for name, weight in self.weights.items():
            if (
                not name.replace("_", "").isalpha()
                or type(weight) is not int
                or not 1 <= weight <= 100
            ):
                raise ValueError("Invalid voice name or weight")

    @classmethod
    def from_profile(cls, profile: Persona) -> "VoiceSettings":
        """Convert the built-in voice to editable weights."""
        blend = profile.blend or ((profile.voice, 1.0),)
        weights = {name: round(weight * 100) for name, weight in blend}
        return cls(profile.engine, weights, profile.speed, profile.effect, profile.intensity)

    def apply(self, profile: Persona) -> Persona:
        """Preserve the persona identity and use its first voice for pronunciation."""
        total = sum(self.weights.values())
        blend = tuple((name, weight / total) for name, weight in self.weights.items())
        return replace(
            profile,
            engine=self.engine,
            voice=blend[0][0],
            speed=self.speed,
            blend=blend if len(blend) > 1 else (),
            effect=self.effect,
            intensity=self.intensity,
        )
