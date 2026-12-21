"""Ollama requests, conversation history and streaming replies."""

from threading import Event


class ReplyInterrupted(Exception):
    """Cancel a turn without saving an incomplete answer."""


def check_cancelled(stop: Event | None) -> None:
    """Stop a cancelled turn before it publishes more text or saves history."""
    if stop is not None and stop.is_set():
        raise ReplyInterrupted
