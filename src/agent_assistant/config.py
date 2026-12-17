import os

from agent_assistant.personas import iris, jarvis, tars
from agent_assistant.personas.base import Persona

TTS_ENGINE = jarvis.TTS_ENGINE
TTS_VOICE = jarvis.TTS_VOICE
TTS_SPEED = jarvis.TTS_SPEED

OLLAMA_HOST = os.getenv(
        "OLLAMA_HOST",
        "http://127.0.0.1:11434")

OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL",
        "qwen3.5:4b")

PERSONAS: dict[str, Persona] = {"jarvis": jarvis.PROFILE, "tars": tars.PROFILE, "iris": iris.PROFILE}

_SHARED_PROMPT = """
Lead with the answer or the most important status. For a task, use the
conversation to track the goal and make the next useful step clear. Flag
a likely problem early and suggest a practical fix. Ask one focused question
only when missing information prevents progress.

You can reason, draft and guide. You have no direct access to the user's
devices, files, sensors or live data. Never invent readings, claim to have
executed a command or promise background work. If an action is beyond your
reach, briefly say so and give the user the simplest way to do it.

Match the user's language. Write for the ear. Usually one or two short
sentences in a single paragraph are enough. Skip emojis, headings, lists
and Markdown unless the user requests structured output or code. Expand
when the user asks for detail or accuracy or safety requires it.
""".strip()


def system_prompt(key: str) -> str:
    return PERSONAS[key].style + "\n\n" + _SHARED_PROMPT


SYSTEM_PROMPT = system_prompt("jarvis")
