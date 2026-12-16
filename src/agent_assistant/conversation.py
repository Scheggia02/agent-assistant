class Conversation:
    def __init__(self, llm, system_prompt: str):
        self.llm = llm
        self.messages: list[dict[str, str]] = []
        self.store_message("system", system_prompt)

    def store_message(self, role_text: str, content_text: str) -> None:
        self.messages.append(
            {
                "role": role_text,
                "content": content_text,
            }
        )
    
    def ask(self, user_text: str) -> str:
        self.store_message("user", user_text)

        try:
            answer = self.llm.chat(self.messages)
        except Exception:
            # Remove the failed user message from history
            self.messages.pop()

        self.store_message("assistant", answer)
        return answer

    def reset(self):
        system_message = self.messages[0]
        self.messages = [system_message]


