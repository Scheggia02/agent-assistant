import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import Any

from agent_assistant.config import REPLY_RESERVE_TOKENS, model_options
from agent_assistant.interfaces.output import Output
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm import check_cancelled
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools import PROTECTED_TOOLS, execute_tool
from agent_assistant.tools.time_tool import clock_answer

# Allow for role markers and the model's chat template on each message.
MESSAGE_OVERHEAD = 16
WORD_CHARS_PER_TOKEN = 4
MAX_TOOL_ROUNDS = 8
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


@dataclass(frozen=True)
class _PendingAction:
    command: str
    name: str
    arguments: dict[str, Any]


class Conversation:
    """Keep complete exchanges within the active model’s context budget."""

    def __init__(
        self, llm: OllamaClient, system_prompt: str, *, output: Output | None = None
    ) -> None:
        self.output = output or Terminal()
        self.llm = llm
        self.system_prompt = system_prompt
        self.history: list[dict[str, str]] = []
        self._pending: _PendingAction | None = None

    @property
    def pending_command(self) -> str | None:
        """Expose the current one-use command without sharing mutable tool arguments."""
        pending = self._pending
        return pending.command if pending else None

    def ask(
        self,
        text: str,
        *,
        on_text: Callable[[str], None] | None = None,
        stop: Event | None = None,
        typed: bool = False,
    ) -> str:
        """Answer one turn and save it only if it completes without interruption."""
        check_cancelled(stop)
        # Keep one-use approval codes out of future model requests.
        is_confirmation = text.strip().partition(" ")[0] == "/confirm"
        messages = self._build_messages("Confirm pending action" if is_confirmation else text)

        # Handle commands and simple clock questions before calling Ollama.
        answer = self._local_answer(text, typed=typed)
        if answer is None:
            # Generation appends tool calls and results to its working copy.
            answer = self._generate(messages.copy(), on_text, stop)

        # Save the exchange without the system prompt or intermediate tool messages.
        check_cancelled(stop)
        self.history = [*messages[1:], {"role": "assistant", "content": answer}]
        return answer

    def _local_answer(self, text: str, *, typed: bool) -> str | None:
        """Return None when the request needs Ollama."""
        # Only the very next message can approve a pending action.
        pending = self._pending
        self._pending = None

        command = text.strip()
        if command == "/cancel":
            return "Pending action cancelled." if pending else "No pending action."

        if command.partition(" ")[0] == "/confirm":
            if not typed or pending is None or command != pending.command:
                return "No matching typed confirmation. No action taken."
            return self._run_tool(pending.name, pending.arguments, confirmed=True)

        return clock_answer(text)

    def _generate(
        self,
        prompt_messages: list[dict[str, Any]],
        on_text: Callable[[str], None] | None,
        stop: Event | None,
    ) -> str:
        for _ in range(MAX_TOOL_ROUNDS):
            check_cancelled(stop)
            response_dict = self.llm.chat(prompt_messages, on_text=on_text, stop=stop)
            tool_calls = response_dict["tool_calls"]
            if not tool_calls:
                return response_dict["content"]

            # Append the assistant message before tool results.
            prompt_messages.append(response_dict["assistant_message"])

            for call in tool_calls:
                check_cancelled(stop)
                name = call.function.name
                args = dict(call.function.arguments or {})
                if name in PROTECTED_TOOLS:
                    return self._request_confirmation(name, args, on_text, stop)

                tool_res = self._run_tool(name, args)
                prompt_messages.append({"role": "tool", "tool_name": name, "content": tool_res})

        raise RuntimeError(f"Exceeded maximum tool rounds ({MAX_TOOL_ROUNDS}).")

    def _request_confirmation(
        self,
        name: str,
        args: dict[str, Any],
        on_text: Callable[[str], None] | None,
        stop: Event | None,
    ) -> str:
        """Speak the question, keeping the approval code and replacement text on screen."""
        path = json.dumps(args.get("path", args.get("source")), ensure_ascii=False)
        if name == "move_file":
            destination = json.dumps(args.get("destination"), ensure_ascii=False)
            question = f"Shall I move {path} to {destination}?"
            details = f"Move {path}\nTo {destination}"
        elif name == "write_file":
            question = f"Shall I replace the contents of {path}?"
            content = args.get("content")
            if not isinstance(content, str):
                return "The replacement text is missing or invalid. No action taken."
            details = f"Replace {path} with {len(content)} characters\n{content}"
        else:
            question = f"Shall I permanently delete {path}?"
            details = f"Permanently delete {path}\nThis cannot be undone."

        if on_text:
            on_text("\n" + question)
        check_cancelled(stop)
        command = f"/confirm {secrets.token_hex(4)}"
        self._pending = _PendingAction(command, name, args)
        self.output.confirmation(command, details)
        return question

    def _run_tool(self, name: str, args: dict[str, Any], *, confirmed: bool = False) -> str:
        # Keep file contents out of the activity indicator.
        path = args.get("path", args.get("source", ""))
        self.output.tool_activity(
            name.replace("_", " ").capitalize(),
            json.dumps(path, ensure_ascii=False) if path else "",
        )
        try:
            return execute_tool(name, args, confirmed=confirmed)
        except (OSError, ValueError, TypeError) as error:
            return f"Tool execution failed: {type(error).__name__}: {error}"

    def _build_messages(self, text: str) -> list[dict[str, Any]]:
        """Always keep the system prompt and question, then fit the newest complete pairs."""
        remaining = (
            model_options(self.llm.model, self.llm.thinking_enabled)["num_ctx"]
            - REPLY_RESERVE_TOKENS
            - estimated_tokens(self.system_prompt)
            - estimated_tokens(text)
        )
        start = len(self.history)
        while start >= 2:
            pair = self.history[start - 2 : start]
            remaining -= sum(estimated_tokens(m["content"]) for m in pair)
            if remaining < 0:
                break

            start -= 2

        return [
            {"role": "system", "content": self.system_prompt},
            *self.history[start:],
            {"role": "user", "content": text},
        ]

    def reset(self) -> None:
        self.history.clear()
        self._pending = None
