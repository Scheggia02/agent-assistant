from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.config import OLLAMA_HOST, OLLAMA_MODEL, SYSTEM_PROMPT
from agent_assistant.conversation import Conversation
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.audio import AudioRecorder

def main():
    print("Starting local robot assistant...")

    llm = OllamaClient(model=OLLAMA_MODEL, host=OLLAMA_HOST)
    conversations = Conversation(llm=llm, system_prompt=SYSTEM_PROMPT)
    audio_recorder = AudioRecorder(device=8)
    audio = audio_recorder.record(3)
    resample = audio_recorder.resample(audio)
    print(f"Resample: {resample.size}")

    print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
    print("Type /quit to exit.\n")

    while True:
        user_text = input("You: ").strip()

        if not user_text:
            continue

        if user_text.lower() in {"/quit", "quit", "exit"}:
            print("Goodbye!")
            break

        try:
            response = conversations.ask(user_text)
            print(f"\nAssistant: {response}\n")

        except (
            ConnectionError,
            HTTPError,
            RequestError,
            ResponseError,
            ValueError,
        ) as error:
            print(f"\nOllama error: {error}")
            print("Check that Ollama is running and your model is available.\n")


if __name__ == "__main__":
    main()
