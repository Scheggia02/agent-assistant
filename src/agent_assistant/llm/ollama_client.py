import sys
from collections.abc import Callable
from dataclasses import dataclass

from httpx import ReadTimeout
from ollama import ChatResponse, Client

from agent_assistant.config import (
    DEFAULT_THINKING,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT_SECONDS,
    model_options,
)


@dataclass
class LlmQueryData:
    messages: list[dict[str, str]]
    on_text_event: Callable[[str], None] | None = None


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.host = host
        self._used = False
        self.thinking_enabled = DEFAULT_THINKING
        self.client = Client(host=host, timeout=OLLAMA_TIMEOUT_SECONDS)

    def set_thinking_enabled(self, is_enabled: bool) -> None:
        self.thinking_enabled = is_enabled

    def list_models(self) -> list[str]:
        return sorted(item.model for item in self.client.list().models if item.model)

    def is_local_chat_model(self, name: str) -> bool:
        """Require local model metadata before selecting an unfamiliar tag automatically."""
        if name.endswith(("-cloud", ":cloud")):
            return False
        info = self.client.show(name)
        return bool(info.modelinfo) and "completion" in (info.capabilities or ())

    def is_current_model(self, name: str) -> bool:
        return name.removesuffix(":latest") == self.model.removesuffix(":latest")

    def set_model(self, name: str) -> None:
        self._unload()
        self.model = name

    def _unload(self) -> None:
        if not self._used:
            return
        self._used = False
        try:
            # A separate connection also works after an interrupted stream.
            with Client(host=self.host, timeout=3.0) as cleanup:
                cleanup.generate(model=self.model, keep_alive=0, stream=False)
        except Exception as error:  # noqa: BLE001
            print(f"Could not unload {self.model}: {error}", file=sys.stderr)

    def close(self) -> None:
        """Release this model without shutting down the shared Ollama server."""
        try:
            self._unload()
        finally:
            self.client.close()

    def chat(self, query: LlmQueryData) -> str:
        if not self.model:
            raise ValueError("Choose an installed chat model with /model <name> first.")
        # An interrupted request can still leave a runner loaded on the server.
        self._used = True
        try:
            return self._request_reply(query)
        except ReadTimeout as error:
            raise ConnectionError(
                f"No data from {self.model} for {OLLAMA_TIMEOUT_SECONDS}s. "
                "Use /model to choose a smaller installed model or retry."
            ) from error

    def _request_reply(self, query: LlmQueryData) -> str:
        response = self.client.chat(
            model=self.model,
            messages=query.messages,
            think=self.thinking_enabled,
            keep_alive=OLLAMA_KEEP_ALIVE,
            options=model_options(self.model, self.thinking_enabled),
            stream=query.on_text_event is not None,
        )
        if isinstance(response, ChatResponse):
            reason = response.done_reason
            answer = (response.message.content or "").strip()
        else:
            assert query.on_text_event is not None
            parts = []
            reason = None
            try:
                for chunk in response:
                    reason = chunk.done_reason
                    if text := chunk.message.content:
                        parts.append(text)
                        query.on_text_event(text)
            finally:
                # Close Ollama's HTTP generator on interruption as well as completion.
                if close := getattr(response, "close", None):
                    close()
            answer = "".join(parts).strip()

        if not answer:
            raise ValueError(f"Ollama returned an empty reply for {self.model}.")
        if reason == "length":
            print(
                "\nOllama reached its token limit. Ask to continue or shorten the prompt.",
                file=sys.stderr,
            )
        return answer
