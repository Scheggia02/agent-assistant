import re
from collections.abc import Callable
from threading import Event

from agent_assistant.config import REPLY_RESERVE_TOKENS, model_options
from agent_assistant.llm import check_cancelled
from agent_assistant.llm.ollama_client import OllamaClient

# Allow for role markers and the model's chat template on each message.
MESSAGE_OVERHEAD = 16
WORD_CHARS_PER_TOKEN = 4
_TOKEN_PARTS = re.compile(r"[a-zA-Z]+|[^ \t]")


def estimated_tokens(text: str) -> int:
    # Ollama has no local tokenizer in this client. Count punctuation, digits
    # and non-ASCII text conservatively, especially for code and equations.
    total = MESSAGE_OVERHEAD
    for part in _TOKEN_PARTS.findall(text):
        if part.isascii():
            total += (len(part) + WORD_CHARS_PER_TOKEN - 1) // WORD_CHARS_PER_TOKEN
        else:
            total += len(part.encode())

    return total


class Conversation:
    """Keep complete exchanges within the active model’s context budget."""

    def __init__(self, llm: OllamaClient, system_prompt: str) -> None:
        self.llm = llm
        self.system_prompt = system_prompt
        self.history: list[dict[str, str]] = []

    def ask(
        self, text: str, *, on_text: Callable[[str], None] | None = None, stop: Event | None = None
    ) -> str:
        """Commit a complete exchange only after a successful, uninterrupted answer."""
        check_cancelled(stop)
        messages = self._build_messages(text)
        answer = self.llm.chat(messages, on_text=on_text, stop=stop)
        check_cancelled(stop)
        self.history = [*messages[1:], {"role": "assistant", "content": answer}]
        return answer

    def _build_messages(self, text: str) -> list[dict[str, str]]:
        """Always keep the system prompt and question, then fit the newest complete pairs."""
        remaining = (
            model_options(self.llm.model, self.llm.thinking_enabled)["num_ctx"]
            - REPLY_RESERVE_TOKENS
            - estimated_tokens(self.system_prompt)
            - estimated_tokens(text)
        )
        start = len(self.history)
        while start >= 2:
            pair = self.history[start - 2 : start]
            remaining -= sum(estimated_tokens(m["content"]) for m in pair)
            if remaining < 0:
                break

            start -= 2

        return [
            {"role": "system", "content": self.system_prompt},
            *self.history[start:],
            {"role": "user", "content": text},
        ]

    def reset(self) -> None:
        self.history.clear()
