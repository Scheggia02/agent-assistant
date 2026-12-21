import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from threading import Event

from httpx import ReadTimeout
from ollama import ChatResponse, Client, Message

from agent_assistant.config import (
    DEFAULT_THINKING,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT_SECONDS,
    model_options,
)
from agent_assistant.llm import ReplyInterrupted
from agent_assistant.tools import TOOLS


@dataclass
class LlmQueryData:
    messages: list[dict[str, str]]
    on_text_event: Callable[[str], None] | None = None
    stop_event: Event | None = None

    def check_cancelled(self) -> None:
        """Trigger an interrupt event if set once llm has answered."""
        if self.stop_event and self.stop_event.is_set():
            raise ReplyInterrupted


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434") -> None:
        self.host = host
        self._used = False
        self.thinking_requested = DEFAULT_THINKING
        self.client = Client(host=host, timeout=OLLAMA_TIMEOUT_SECONDS)
        self.capabilities: frozenset[str] = frozenset()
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

    def list_models(self) -> list[str]:
        return sorted(item.model for item in self.client.list().models if item.model)

    def is_current_model(self, name: str) -> bool:
        return name.removesuffix(":latest") == self.model.removesuffix(":latest")

    @property
    def supports_thinking(self) -> bool:
        return "thinking" in self.capabilities

    @property
    def supports_tools(self) -> bool:
        return "tools" in self.capabilities

    def set_model(self, model_name: str) -> None:
        # The order matters. We validate the new model before unloading
        # the current one. If validation fails, the current model remains available.
        capabilities = self._get_capabilities(model_name) if model_name else frozenset()

        self._unload()
        self.model = model_name
        self.capabilities = capabilities

    def _get_capabilities(self, model_name: str) -> frozenset[str]:
        """Return the capabilities of a compatible local chat model."""
        if model_name.lower().removesuffix(":latest").endswith(("-cloud", ":cloud")):
            raise ValueError("Select a local model.")

        info = self.client.show(model_name)
        capabilities = frozenset(info.capabilities or ())

        if not info.modelinfo or "completion" not in capabilities:
            raise ValueError(f"{model_name} is not a supported local chat model.")

        return capabilities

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

    def chat(self, query: LlmQueryData) -> str | Message:
        query.check_cancelled()
        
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

    def _request_reply(self, query: LlmQueryData) -> str | Message:
        
        response: Iterator[ChatResponse] | ChatResponse = self.client.chat(
            model=self.model,
            messages=query.messages,
            think=self.thinking_enabled if self.supports_thinking else None,
            tools=TOOLS if self.supports_tools else None,
            keep_alive=OLLAMA_KEEP_ALIVE,
            options=model_options(self.model, self.thinking_enabled),
            stream=query.on_text_event is not None,
        )
        chunks = [response] if isinstance(response, ChatResponse) else response
        parts: list[str] = []
        calls: list[Message.ToolCall] = []
        reason = None
        try:
            for chunk in chunks:
                query.check_cancelled()
                
                reason = chunk.done_reason
                calls.extend(chunk.message.tool_calls or ())
                if text := chunk.message.content:
                    parts.append(text)
                    if query.on_text_event:
                        query.on_text_event(text)
                        query.check_cancelled()

                #print("Input tokens:", chunk.prompt_eval_count)
                #print("Output tokens:", chunk.eval_count)
                
        finally:
            if close := getattr(response, "close", None):
                close()

        # Check if the user or else canceled the operation 
        query.check_cancelled()

        answer = "".join(parts).strip()
        if calls:
            if not self.supports_tools or reason == "length":
                raise ValueError("Unexpected or truncated tool request.")
            return Message(role="assistant", content=answer, tool_calls=calls)
        if not answer:
            raise ValueError(f"Ollama returned an empty reply for {self.model}.")
        if reason == "length":
            print(
                "\nOllama reached its token limit. Ask to continue or shorten the prompt.",
                file=sys.stderr,
            )
        return answer
