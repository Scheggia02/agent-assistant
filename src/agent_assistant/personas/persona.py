from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    name: str
    description: str
    style: str
    engine: str
    voice: str
    speed: float
    blend: tuple[tuple[str, float], ...] = ()
    effect: str = "A"
    intensity: int = 100

    @property
    def wake_phrase(self) -> str:
        return f"Hey {self.name}"
