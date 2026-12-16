from ollama import Client


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434"):
        self.model = model
        self.client = Client(host=host)

    def chat(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat(model=self.model, messages=messages)

        answer = (response.message.content or "").strip()
        if not answer:
            raise ValueError(f"Ollama returned an empty reply for {self.model}.")
        return answer
