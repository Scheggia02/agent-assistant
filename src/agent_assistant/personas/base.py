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
    wake_tokens: str = ""

    @property
    def wake_phrase(self) -> str:
        return f"Hey {self.name}"
