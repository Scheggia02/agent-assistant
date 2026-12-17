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

    def ask(self, user_text: str, on_text_event=None) -> str:
        user_message = {"role": "user", "content": user_text}
        messages = [*self.messages, user_message]
        answer = (
            self.llm.chat(messages)
            if on_text_event is None
            else self.llm.chat(messages, on_text_event=on_text_event)
        )

        self.messages.append(user_message)
        self.store_message("assistant", answer)
        return answer

    def set_system_prompt(self, prompt: str) -> None:
        self.messages[0] = {"role": "system", "content": prompt}

    def reset(self):
        system_message = self.messages[0]
        self.messages = [system_message]
