import sys
from collections.abc import Callable

from ollama import Client

from agent_assistant.config import OLLAMA_KEEP_ALIVE, OLLAMA_THINK, model_options


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434"):
        self.model = model
        self.host = host
        self._used = False
        self.client = Client(host=host)

    def close(self) -> None:
        """Release this model without shutting down the shared Ollama server."""
        try:
            if self._used:
                self._used = False
                # A separate, short-lived connection also works after an interrupted stream.
                with Client(host=self.host, timeout=3.0) as cleanup:
                    cleanup.generate(model=self.model, keep_alive=0, stream=False)
                    
        except Exception as error:  # noqa: BLE001
            print(f"Could not unload {self.model}: {error}", file=sys.stderr)
        finally:
            self.client.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        on_text_event: Callable[[str], None] | None = None,
    ) -> str:
        # An interrupted request can still leave a runner loaded on the server.
        self._used = True
        response = self.client.chat(
            model=self.model,
            messages=messages,
            think=OLLAMA_THINK,
            keep_alive=OLLAMA_KEEP_ALIVE,
            options=model_options(self.model),
            stream=on_text_event is not None,
        )
        if on_text_event is None:
            reason = response.done_reason
            answer = (response.message.content or "").strip()
        else:
            parts = []
            reason = None
            try:
                for chunk in response:
                    reason = chunk.done_reason
                    if text := chunk.message.content:
                        parts.append(text)
                        on_text_event(text)
            finally:
                # Close Ollama's HTTP generator on interruption as well as completion.
                if close := getattr(response, "close", None):
                    close()
            answer = "".join(parts).strip()

        if not answer:
            raise ValueError(f"Ollama returned an empty reply for {self.model}.")
        if reason == "length":
            print("\nOllama reached its token limit. Ask to continue or shorten the prompt.", file=sys.stderr)
        return answer
