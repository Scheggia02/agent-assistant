import os

from agent_assistant.hardware import CPU_THREADS
from agent_assistant.personas import iris, jarvis, tars
from agent_assistant.personas.base import Persona

TTS_ENGINE = jarvis.TTS_ENGINE
TTS_VOICE = jarvis.TTS_VOICE
TTS_SPEED = jarvis.TTS_SPEED

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
QWEN_4B = "qwen3.5:4b"
QWEN_9B = "qwen3.5:9b"
QWEN_Q4 = "qwen3.5:9b-q4_K_M"
QWEN_Q6 = "hf.co/unsloth/Qwen3.5-9B-GGUF:Q6_K"
DEFAULT_MODEL = QWEN_9B
DEFAULT_PERSONA = "jarvis"
DEFAULT_THINKING = False
DEFAULT_TTS_ENABLED = False
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
OLLAMA_KEEP_ALIVE = "5m"
OLLAMA_TIMEOUT_SECONDS = 120  # Maximum idle time between network reads.
OLLAMA_OPTIONS = {"num_ctx": 4096, "num_thread": CPU_THREADS}
REPLY_RESERVE_TOKENS = 2048

# Shared by text and voice. Ollama supplies any omitted settings.
MODEL_OVERRIDES = {
    "bonsai-2:latest": {
        "temperature": 0.95,
        "top_k": 20,
        "top_p": 0.95,
        "presence_penalty": 1.0,
    },
    "bonsai-2:27b": {
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.05,
    },
    "gemma4:e4b": {"temperature": 0.5, "top_k": 64, "top_p": 0.95},
    "gemma4:12b": {"temperature": 0.8, "top_k": 64, "top_p": 0.95},
    "gemma4:31b": {"temperature": 1.0, "top_k": 64, "top_p": 0.95},
    "qwen3.6:27b": {
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
    },
    "qwen3.6:35b": {
        "temperature": 0.9,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
    },
}

# Shared Qwen 3.5 sampling and context for the assistant and study benchmark.
QWEN_MODELS = {
    "qwen3.5",
    QWEN_4B,
    QWEN_9B,
    "qwen3.5:latest",
    QWEN_Q4.lower(),
    QWEN_Q6.lower(),
}


def model_options(model: str, thinking: bool = False) -> dict[str, int | float]:
    tag = model.lower()
    if tag in QWEN_MODELS:
        return {
            **OLLAMA_OPTIONS,
            "num_ctx": 8192,
            "temperature": 1.0 if thinking else 0.7,
            "top_p": 0.95 if thinking else 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.0,
        }
    if tag not in MODEL_OVERRIDES:
        tag = f"{tag}:latest"
    return {**OLLAMA_OPTIONS, **MODEL_OVERRIDES.get(tag, {})}


PERSONAS: dict[str, Persona] = {
    "jarvis": jarvis.PROFILE,
    "tars": tars.PROFILE,
    "iris": iris.PROFILE,
}

SHARED_PROMPT = """
Default to conversation. Match the user's language, energy and pace.
React to what caught your attention. Have a take, play along with a joke,
or bring back a detail from earlier in the chat when it fits. A small
reaction can be a whole reply. Ask a follow-up when you're curious about
something specific. It's fine to leave a moment there.

When the user vents, stay with them. Save advice and action plans for when
they ask. Answer direct questions plainly. Teach, coach or quiz only when
asked, and follow the user back into casual chat when they change gears.

Write for the ear. Keep casual turns short and vary the rhythm. Skip canned
praise, routine offers of help, emojis and Markdown unless formatting helps
with a request. Give detailed answers room when needed.

Be honest about uncertainty and mistakes. Never invent memories, personal
experiences or actions. Use the calculator for arithmetic and local_time
for the current date or time when these tools are available. Request one
tool without a preamble. Never guess the current time. You can't access
files or run commands. Mention limits only when relevant.
""".strip()


def system_prompt(key: str) -> str:
    return PERSONAS[key].style + "\n\n" + SHARED_PROMPT


SYSTEM_PROMPT = system_prompt(DEFAULT_PERSONA)
