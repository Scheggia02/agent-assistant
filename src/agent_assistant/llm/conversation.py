import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from threading import Event
from typing import Any

from agent_assistant.config import REPLY_RESERVE_TOKENS, SEARCH_MAX_ROUNDS, model_options
from agent_assistant.interfaces.output import OutputInterface
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm import check_cancelled
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools import PROTECTED_TOOLS, TOOLS_SCHEMA, execute_tool
from agent_assistant.tools.time_tool import APP_TIMEZONE, clock_answer
from agent_assistant.tools.web_search_tool import search_query

# Allow for role markers and the model's chat template on each message.
MESSAGE_OVERHEAD = 16
WORD_CHARS_PER_TOKEN = 4
MAX_TOOL_ROUNDS = 8
WEB_TOOLS = [tool for tool in TOOLS_SCHEMA if tool["function"]["name"] == "search_web"]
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
        self, llm: OllamaClient, system_prompt: str, *, output: OutputInterface | None = None
    ) -> None:
        self.output = output or Terminal()
        self.llm = llm
        self.system_prompt = system_prompt
        self.history: list[dict[str, str]] = []
        self._pending_user_action: _PendingAction | None = None

    @property
    def pending_user_command(self) -> str | None:
        """Expose the current one-use command without sharing mutable tool arguments."""
        pending = self._pending_user_action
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
        pending = self._pending_user_action
        self._pending_user_action = None

        command = text.strip()
        if command in {"/cancel", "cancel"}:
            return "Pending action cancelled." if pending else "No pending action."

        if command.partition(" ")[0] in {"/confirm", "confirm"}:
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
        question = prompt_messages[-1]["content"]
        used_workspace = False
        queries: list[str] = []
        sources: dict[str, str] = {}
        # Once search starts, its own limit leaves room for a final answer.
        for round_index in range(MAX_TOOL_ROUNDS + SEARCH_MAX_ROUNDS):
            if not queries and round_index >= MAX_TOOL_ROUNDS:
                break
            check_cancelled(stop)
            if queries:
                # After a search, offer only search until the final answer is due.
                tools = WEB_TOOLS if len(queries) < SEARCH_MAX_ROUNDS else None
                response_dict = self.llm.chat(
                    prompt_messages, on_text=on_text, stop=stop, tools=tools
                )
            else:
                response_dict = self.llm.chat(prompt_messages, on_text=on_text, stop=stop)

            check_cancelled(stop)
            tool_calls = response_dict["tool_calls"]
            if not tool_calls:
                if sources:
                    self.output.write_secondary_activity("\n\nWeb sources:")
                    for url, title in sources.items():
                        self.output.write_secondary_activity(
                            f"\n- {title[:40]} — {url[:50]}", url=url
                        )
                return response_dict["content"]

            # Reject mixed actions even if the model ignores the advertised tools.
            searching = any(call.function.name == "search_web" for call in tool_calls)
            if queries and not searching:
                return "Workspace actions require a separate request after a web search."
            prompt_messages.append(response_dict["assistant_message"])
            if searching:
                if used_workspace or len(tool_calls) != 1:
                    return "Please ask for the web search separately from other actions."
                if len(queries) >= SEARCH_MAX_ROUNDS:
                    return "I reached the search limit for this question."

                args = dict(tool_calls[0].function.arguments or {})
                try:
                    result = self._search_round(question, args, queries, sources, stop)
                except (ValueError, TypeError) as error:
                    return str(error)
                if not sources and len(queries) >= SEARCH_MAX_ROUNDS:
                    return "I couldn't find usable web results for that question."
                prompt_messages.append(
                    {"role": "tool", "tool_name": "search_web", "content": result}
                )
                continue

            for call in tool_calls:
                check_cancelled(stop)
                name = call.function.name
                args = dict(call.function.arguments or {})
                if name != "get_current_time":
                    used_workspace = True
                if name in PROTECTED_TOOLS:
                    return self._request_confirmation(name, args, on_text, stop)

                tool_res = self._run_tool(name, args)
                prompt_messages.append({"role": "tool", "tool_name": name, "content": tool_res})

        raise RuntimeError(f"Exceeded maximum tool rounds ({MAX_TOOL_ROUNDS}).")

    def _search_round(
        self,
        question: str,
        args: dict[str, Any],
        queries: list[str],
        sources: dict[str, str],
        stop: Event | None,
    ) -> str:
        """Keep URLs for display and send only fresh snippets back to the model."""
        query = search_query(question, args.get("query", ""))
        key = query.casefold()
        # A repeated request uses a round, but never sends a second network request.
        repeated = key in queries
        queries.append(key)
        if repeated:
            return "Query already searched. Answer from the evidence or use a different query."

        self.output.tool_activity("Searching the web", query)
        response = json.loads(execute_tool("search_web", {"query": query}))
        check_cancelled(stop)
        results = response["results"]
        raw = response["raw_count"]
        self.output.tool_activity("Search results", f"{raw} raw, {len(results)} accepted")
        snippets = []
        for item in results:
            if item["url"] not in sources:
                sources[item["url"]] = item["title"]
                snippets.append({"title": item["title"], "snippet": item["snippet"]})
        if not snippets:
            return (
                "No new evidence. Try a different source, such as the official site "
                "or release notes. Omit unrequested years."
            )
        return json.dumps(snippets, ensure_ascii=False)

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

        elif name == "delete_file":
            question = f"Shall I permanently delete {path}?"
            details = f"Permanently delete {path}\nThis cannot be undone."
        else:
            return f"Tool execution request failed: {name}"

        if on_text:
            on_text("\n" + question)

        check_cancelled(stop)
        command = "/confirm"
        self._pending_user_action = _PendingAction(command, name, args)
        self.output.confirmation(command, details)
        return question

    def _run_tool(self, name: str, args: dict[str, Any], *, confirmed: bool = False) -> str:
        # Keep file contents out of the activity indicator.
        path = args.get("path", args.get("source", ""))

        try:
            tool_ret_value = execute_tool(name, args, confirmed=confirmed)
            self.output.tool_activity(
                name.replace("_", " ").capitalize(),
                json.dumps(path, ensure_ascii=False) if path else tool_ret_value,
            )
            return tool_ret_value

        except (OSError, ValueError, TypeError) as error:
            return f"Tool execution failed: {type(error).__name__}: {error}"

    def _dated_prompt(self) -> str:
        today = datetime.now(APP_TIMEZONE).date()
        return f"{self.system_prompt}\n\nCurrent date ({APP_TIMEZONE}): {today}"

    def context_usage(self) -> tuple[int, int]:
        """Estimate retained tokens including the persona, excluding transient tool calls."""
        limit = model_options(self.llm.model, self.llm.thinking_enabled)["num_ctx"]
        used = estimated_tokens(self._dated_prompt())
        used += sum(estimated_tokens(message["content"]) for message in self.history)
        return used, int(limit)

    def context_warning(self, draft: str) -> str:
        """Use the same budget as the next request, including the reserved reply."""
        used, limit = self.context_usage()
        cost = estimated_tokens(draft) + REPLY_RESERVE_TOKENS
        if used + cost <= limit:
            return ""
        if estimated_tokens(self._dated_prompt()) + cost > limit:
            return "This message may leave too little context for a full reply."
        return "The next message will leave older turns out of the model’s context."

    def _build_messages(self, text: str) -> list[dict[str, Any]]:
        """Always keep the system prompt and question, then fit the newest complete pairs."""
        prompt = self._dated_prompt()
        remaining = (
            model_options(self.llm.model, self.llm.thinking_enabled)["num_ctx"]
            - REPLY_RESERVE_TOKENS
            - estimated_tokens(prompt)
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
            {"role": "system", "content": prompt},
            *self.history[start:],
            {"role": "user", "content": text},
        ]

    def reset(self) -> None:
        self.history.clear()
        self._pending_user_action = None
