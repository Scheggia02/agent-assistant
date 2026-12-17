import sys
from collections.abc import Callable

from ollama import Client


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
        except Exception as error:
            print(f"Could not unload {self.model}: {error}", file=sys.stderr)
        finally:
            self.client.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        # An interrupted request can still leave a runner loaded on the server.
        self._used = True
        response = self.client.chat(
            model=self.model,
            messages=messages,
            think=False,
            keep_alive="1m",
            options={"num_ctx": 4096, "num_thread": 10},
            stream=on_text is not None,
        )
        if on_text is None:
            answer = (response.message.content or "").strip()
        else:
            parts = []
            try:
                for chunk in response:
                    if text := chunk.message.content:
                        parts.append(text)
                        on_text(text)
            finally:
                # Close Ollama's HTTP generator on interruption as well as completion.
                if close := getattr(response, "close", None):
                    close()
            answer = "".join(parts).strip()

        if not answer:
            raise ValueError(f"Ollama returned an empty reply for {self.model}.")
        return answer
