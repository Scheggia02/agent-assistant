
from agent_assistant.config import OLLAMA_HOST, OLLAMA_MODEL, SYSTEM_PROMPT
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.conversation import Conversation

def main():
    print("Starting local robot assistant...")

    llm = OllamaClient(
            model=OLLAMA_MODEL,
            host=OLLAMA_HOST)

    conversations = Conversation(
            llm=llm,
            system_prompt=SYSTEM_PROMPT)
    
    print(f"Connected to Ollama using model: {OLLAMA_MODEL}, at Host: {OLLAMA_HOST}")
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

        except Exception as error:
            print(f"\nThere was an error: {error}")
            print("Check that Ollama is running and your model is available.\n")


if __name__ == "__main__":
    main()
