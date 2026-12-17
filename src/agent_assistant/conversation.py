import re

from agent_assistant.config import OLLAMA_OPTIONS, REPLY_RESERVE_TOKENS

# Allow for role markers and the model's chat template on each message.
MESSAGE_OVERHEAD = 16
WORD_CHARS_PER_TOKEN = 4
_TOKEN_PARTS = re.compile(r"[a-zA-Z]+|[^ \t]")


def estimated_tokens(text: str) -> int:
    # Ollama has no local tokenizer in this client. Count punctuation, digits
    # and non-ASCII text conservatively, especially for code and equations.
    total = MESSAGE_OVERHEAD
    for part in _TOKEN_PARTS.findall(text):
        if part.isascii():
            total += (len(part) + WORD_CHARS_PER_TOKEN - 1) // WORD_CHARS_PER_TOKEN
        else:
            total += len(part.encode())
    return total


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
        # Keep the system message and current question, then fit the newest
        # complete exchanges. Do not change history if the request fails.
        system = self.messages[0]
        remaining = (
            OLLAMA_OPTIONS["num_ctx"]
            - REPLY_RESERVE_TOKENS
            - estimated_tokens(system["content"])
            - estimated_tokens(user_text)
        )
        start = len(self.messages)
        while start >= 3:
            pair = self.messages[start - 2 : start]
            remaining -= sum(estimated_tokens(m["content"]) for m in pair)
            if remaining < 0:
                break
            start -= 2
        messages = [system, *self.messages[start:], user_message]
        answer = (
            self.llm.chat(messages)
            if on_text_event is None
            else self.llm.chat(messages, on_text_event=on_text_event)
        )

        self.messages = [*messages, {"role": "assistant", "content": answer}]
        return answer

    def set_system_prompt(self, prompt: str) -> None:
        self.messages[0] = {"role": "system", "content": prompt}

    def reset(self):
        system_message = self.messages[0]
        self.messages = [system_message]
