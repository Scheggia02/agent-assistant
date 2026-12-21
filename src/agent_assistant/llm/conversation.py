import re
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

from agent_assistant.config import REPLY_RESERVE_TOKENS, model_options
from agent_assistant.llm.ollama_client import LlmQueryData, OllamaClient
from agent_assistant.tools import COMMANDS, execute

# Allow for role markers and the model's chat template on each message.
MESSAGE_OVERHEAD = 16
WORD_CHARS_PER_TOKEN = 4
TOOL_SCHEMA_RESERVE = 256
_TOKEN_PARTS = re.compile(r"[a-zA-Z]+|[^ \t]")


@dataclass
class UserQueryData:
    text: str
    on_text_event: Callable[[str], None] | None = None
    stop: Event | None = None
    on_tool: Callable[[], None] | None = None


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


def store_prompt(prompt_list: list[dict[str, str]], role: str, content: str) -> None:
    prompt_list.append(
        {
            "role": role,
            "content": content,
        }
    )

class Conversation:
    """Keep complete exchanges within the active model’s context budget."""

    def __init__(self, llm: OllamaClient, system_prompt: str) -> None:
        self.llm = llm
        self.system_prompts: list[dict[str, str]] = []
        self.history: list[dict[str, str]] = []
        self.store_system_prompt(system_prompt)

    def store_system_prompt(self, content_text: str) -> None:
        store_prompt(self.system_prompts, "system", content_text)

    def store_user_prompt(self, content_text: str) -> None:
        store_prompt(self.history, "user", content_text)

    def ask(self, user_query: UserQueryData) -> str:
        user_message = {"role": "user", "content": user_query.text}
        # Keep the system message and current question, then fit the newest
        # complete exchanges. Do not change history if the request fails.
        system = self.system_prompts
        
        remaining = (
            model_options(self.llm.model, self.llm.thinking_enabled)["num_ctx"]
            - REPLY_RESERVE_TOKENS
            - (TOOL_SCHEMA_RESERVE if self.llm.supports_tools else 0)
            - sum(estimated_tokens(prompt["content"]) for prompt in system)
            - estimated_tokens(user_query.text)
        )

        start = len(self.history)
        while start >= 2:
            pair = self.history[start - 2 : start]
            remaining -= sum(estimated_tokens(m["content"]) for m in pair)
            if remaining < 0:
                break
            start -= 2

        history = self.history[start:]
        llm_query = LlmQueryData(
            messages=[*system, *history, user_message],
            on_text_event=user_query.on_text_event,
            stop_event=user_query.stop,
        )
        answer = self._answer(llm_query, user_query)
        llm_query.check_cancelled()

        self.history = [*history, user_message, {"role": "assistant", "content": answer}]
        return answer

    def _answer(self, query: LlmQueryData, user: UserQueryData) -> str:
        """Return authoritative results directly for the two single-step tools."""

        # Check it was not canceled already
        query.check_cancelled()

        command, *args = user.text.strip().split(maxsplit=1) or [""]
        prefix = ""
        
        if command.lower() in COMMANDS:
            name = COMMANDS[command.lower()]
            arguments = {"expression": args[0]} if args else {}
        else:
            reply = self.llm.chat(query)
            if isinstance(reply, str):
                return reply
                
            calls = reply.tool_calls or ()
            if len(calls) != 1:
                raise ValueError("Ask for one tool operation at a time.")

            # Gather tool info
            name = calls[0].function.name
            arguments = calls[0].function.arguments
            if reply.content:
                prefix = reply.content + "\n"

        # Check again cancelled after sending the query
        query.check_cancelled()
        if user.on_tool:
            user.on_tool()

        try:
            result = execute(name, arguments)
        except ValueError as error:
            result = f"Tool error: {error}"

        # Check again canceled event after tool job is done
        query.check_cancelled()
        
        if query.on_text_event:
            query.on_text_event(("\n" if prefix else "") + result)
            
        return prefix + result

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompts[0] = {"role": "system", "content": prompt}

    def reset(self) -> None:
        self.history.clear()
