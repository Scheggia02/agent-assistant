import os

OLLAMA_HOST = os.getenv(
        "OLLAMA_HOST",
        "http://127.0.0.1:11434")

OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL",
        "qwen3:4b")

SYSTEM_PROMPT = """
You are a helpful, friendly local AI assistant.

You communicate clearly and naturally.
You keep answers concise when speaking aloud.
You do not pretend to have performed actions you have not performed.
"""
