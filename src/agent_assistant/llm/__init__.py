"""Ollama requests, conversation history and streaming replies."""


class ReplyInterrupted(Exception):
    """Cancel a turn without saving an incomplete answer."""
