import sys
from collections.abc import Callable, Iterator, Sequence
from threading import Event
from typing import Any

from httpx import ReadTimeout
from ollama import ChatResponse, Client

from agent_assistant.config import (
    DEFAULT_THINKING,
    OLLAMA_KEEP_ALIVE_TIME,
    OLLAMA_TIMEOUT_SECONDS,
    model_options,
)
from agent_assistant.llm import check_cancelled
from agent_assistant.tools import TOOLS_SCHEMA


def model_key(name: str) -> str:
    """Ollama accepts both the bare name and its explicit latest tag."""
    return name.removesuffix(":latest")


_TOKEN_LIMIT_ERROR = "length"


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434") -> None:
        self.host = host
        self._used = False
        self.thinking_requested = DEFAULT_THINKING
        self.client = Client(host=host, timeout=OLLAMA_TIMEOUT_SECONDS)
        self.capabilities: frozenset[str] = frozenset()
        self.context_limit: int | None = None
        self.model = ""
        if model:
            try:
                self.set_model(model)
            except BaseException:
                self.client.close()
                raise

    @property
    def thinking_enabled(self) -> bool:
        return self.thinking_requested and self.supports_thinking

    def set_thinking_enabled(self, is_enabled: bool) -> None:
        self.thinking_requested = is_enabled

    def check_thinking_status(self) -> str:
        if self.thinking_requested and not self.supports_thinking:
            return "Thinking requested but unavailable on this model."

        return f"Thinking mode {'on' if self.thinking_enabled else 'off'}."

    def list_models(self) -> list[str]:
        return sorted(item.model for item in self.client.list().models if item.model)

    def is_current_model(self, name: str) -> bool:
        return model_key(name) == model_key(self.model)

    @property
    def supports_thinking(self) -> bool:
        return "thinking" in self.capabilities

    def set_model(self, model_name: str) -> None:
        # The order matters. We validate the new model before unloading
        # the current one. If validation fails, the current model remains available.
        capabilities, limit = self._model_info(model_name) if model_name else (frozenset(), None)

        self._unload()
        self.model = model_name
        self.capabilities = capabilities
        self.context_limit = limit

    def _model_info(self, model_name: str) -> tuple[frozenset[str], int | None]:
        """Return the capabilities of a compatible local chat model."""
        if model_key(model_name.lower()).endswith(("-cloud", ":cloud")):
            raise ValueError("Select a local model.")

        info = self.client.show(model_name)
        capabilities = frozenset(info.capabilities or ())

        if not info.modelinfo or "completion" not in capabilities:
            raise ValueError(f"{model_name} is not a supported local chat model.")

        architecture = info.modelinfo.get("general.architecture")
        limit = info.modelinfo.get(f"{architecture}.context_length")
        return capabilities, limit if isinstance(limit, int) else None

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

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_text: Callable[[str], None] | None = None,
        stop: Event | None = None,
        tools: Sequence[dict[str, Any]] | None = TOOLS_SCHEMA,
    ) -> dict[str, Any]:
        check_cancelled(stop)

        if not self.model:
            raise ValueError("Choose an installed chat model with /model <name> first.")

        # An interrupted request can still leave a runner loaded on the server.
        self._used = True

        try:
            return self._request_reply(messages, on_text, stop, tools)
        except ReadTimeout as error:
            raise ConnectionError(
                f"No data from {self.model} for {OLLAMA_TIMEOUT_SECONDS}s. "
                "Use /model to choose a smaller installed model or retry."
            ) from error

    def _request_reply(
        self,
        messages: list[dict[str, Any]],
        on_text: Callable[[str], None] | None,
        stop: Event | None,
        tools: Sequence[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        response: Iterator[ChatResponse] | ChatResponse = self.client.chat(
            model=self.model,
            messages=messages,
            keep_alive=OLLAMA_KEEP_ALIVE_TIME,
            tools=tools if "tools" in self.capabilities else None,
            think=self.thinking_enabled if self.supports_thinking else None,
            stream=on_text is not None,
            options=model_options(self.model, self.thinking_enabled),
        )
        chunks = [response] if isinstance(response, ChatResponse) else response

        thinking = ""
        content = ""
        tool_calls = []
        reason = None

        try:
            for chunk in chunks:
                check_cancelled(stop)
                reason = chunk.done_reason

                thinking += chunk.message.thinking or ""
                if content_text := chunk.message.content:
                    content += content_text
                    if on_text:
                        on_text(content_text)
                        check_cancelled(stop)

                if chunk.message.tool_calls:
                    tool_calls.extend(chunk.message.tool_calls)
        finally:
            close = getattr(chunks, "close", None)
            if close:
                close()

        check_cancelled(stop)

        if reason == _TOKEN_LIMIT_ERROR:
            print(
                "\nOllama reached its token limit. Ask to continue or shorten the prompt.",
                file=sys.stderr,
            )

        content = content.strip()
        if not content and not tool_calls:
            raise ValueError("Ollama returned an empty reply.")

        assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            assistant_message["thinking"] = thinking
        if tool_calls:
            assistant_message["tool_calls"] = [
                call.model_dump(exclude_none=True) for call in tool_calls
            ]

        return {
            "thinking": thinking,
            "content": content,
            "tool_calls": tool_calls,
            "assistant_message": assistant_message,
        }
