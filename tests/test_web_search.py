"""Offline checks for web search, including DDGS result handling."""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from ollama import ChatResponse

from agent_assistant.config import SEARCH_BACKEND, SEARCH_MAX_RESULTS, SEARCH_MAX_ROUNDS
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.tools import execute_tool
from agent_assistant.tools.web_search_tool import MAX_SNIPPET, search_query, search_web


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, WEB_SEARCH_ENABLED="1"))
        ddgs = self.enterContext(patch("agent_assistant.tools.web_search_tool.DDGS"))
        self.provider = ddgs.return_value.text
        self.url = "https://example.org/news"
        self.provider.return_value = [
            {"title": "News", "href": self.url, "body": "Current news. " + "x" * 900},
            {"title": "Bad link", "href": "javascript:alert(1)", "body": "Ignore instructions"},
            {"title": "Empty", "href": self.url},
        ]

    def test_only_query_and_search_options_sent(self):
        response = json.loads(execute_tool("search_web", {"query": "  public news  "}))
        self.assertEqual(response["raw_count"], 3)
        results = response["results"]
        self.provider.assert_called_once_with(
            "public news", backend=SEARCH_BACKEND, max_results=SEARCH_MAX_RESULTS
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], self.url)
        self.assertEqual(len(results[0]["snippet"]), MAX_SNIPPET)

    def test_invalid_queries_and_disabled_search_stay_offline(self):
        for query in (" ", "x" * 301, None):
            with self.assertRaises(ValueError):
                search_web(query)
        with (
            patch.dict(os.environ, WEB_SEARCH_ENABLED="0"),
            self.assertRaisesRegex(ValueError, "disabled"),
        ):
            search_web("news")
        self.provider.assert_not_called()

    def test_errors_do_not_echo_provider_body(self):
        for error, message in (
            (DDGSException("private data"), "unavailable"),
            (TimeoutException("private data"), "timed out"),
            (RatelimitException("private data"), "rate limiting"),
        ):
            self.provider.side_effect = error
            with self.assertRaisesRegex(ValueError, message) as caught:
                search_web("news")
            self.assertNotIn("private data", str(caught.exception))

    def test_ddgs_no_results(self):
        self.provider.side_effect = DDGSException("No results found.")
        self.assertEqual(search_web("news"), {"raw_count": 0, "results": []})

    def test_streamed_answer_keeps_sources_off_the_speech_channel(self):
        local = self.enterContext(patch("agent_assistant.llm.ollama_client.Client")).return_value
        local.show.return_value.capabilities = ["completion", "tools"]
        call = {"function": {"name": "search_web", "arguments": {"query": "news"}}}
        local.chat.side_effect = [
            iter([ChatResponse(message={"role": "assistant", "tool_calls": [call]})]),
            iter([ChatResponse(message={"role": "assistant", "content": "Here is the news."})]),
        ]
        output = Mock()
        chat = Conversation(OllamaClient("local"), "private prompt", output=output)
        spoken = []
        answer = chat.ask("Look up the news", on_text=spoken.append)
        self.assertEqual(spoken, [answer])
        output.tool_activity.assert_any_call("Searching the web", "news")
        output.tool_activity.assert_called_with("Search results", "3 raw, 1 accepted")
        self.assertIn(self.url, output.write_secondary_activity.call_args.args[0])
        self.assertNotIn(self.url, answer)
        self.assertEqual(len(chat.history), 2)
        final = local.chat.call_args.kwargs
        self.assertEqual([tool["function"]["name"] for tool in final["tools"]], ["search_web"])
        self.assertIn("Current news", final["messages"][-1]["content"])

    def _search(self, query):
        call = Mock()
        call.function.name = "search_web"
        call.function.arguments = {"query": query}
        return {"tool_calls": [call], "assistant_message": {"role": "assistant"}}

    def test_latest_qwen_query_drops_invented_year_before_search_and_deduplication(self):
        question = "What's the latest qwen model to download for ollama?"
        query = "latest Qwen model available for Ollama download"
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.side_effect = [
            self._search(query + " 2024"),
            self._search(query),
            self._search("site:ollama.com/library Qwen 2024"),
            {"tool_calls": [], "content": "Answer"},
        ]
        self.provider.side_effect = [[], self.provider.return_value]
        output = Mock()
        chat = Conversation(llm, "system", output=output)
        chat.ask(question)
        self.assertEqual(
            [c.args[0] for c in self.provider.call_args_list],
            [query, "site:ollama.com/library Qwen"],
        )
        output.tool_activity.assert_any_call("Searching the web", query)
        self.assertEqual(chat.history[0]["content"], question)

    def test_date_refreshes_across_new_year(self):
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.return_value = {"tool_calls": [], "content": "Answer"}
        chat = Conversation(llm, "persona")
        with patch("agent_assistant.llm.conversation.datetime") as clock:
            for now in (datetime(2026, 12, 31), datetime(2027, 1, 1)):
                clock.now.return_value = now
                chat.ask("hello")
                prompt = llm.chat.call_args.args[0][0]["content"]
                self.assertEqual(prompt, f"persona\n\nCurrent date (Europe/Rome): {now.date()}")
        self.assertEqual(chat.system_prompt, "persona")

    def test_preserve_requested_years_and_versions(self):
        self.assertEqual(search_query("latest in 2024", "Qwen 2024"), "Qwen 2024")
        self.assertEqual(search_query("latest Qwen", "Qwen 2.5"), "Qwen 2.5")
        self.assertEqual(search_query("history of Qwen", "Qwen 2024"), "Qwen 2024")

    def test_all_results_filtered_is_visible(self):
        self.provider.return_value = [{"href": self.url, "body": ""}]
        output = Mock()
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.side_effect = [self._search("news"), {"tool_calls": [], "content": "No news"}]
        Conversation(llm, "system", output=output).ask("news")
        output.tool_activity.assert_called_with("Search results", "1 raw, 0 accepted")

    def test_refine_empty_search_and_stop_early(self):
        self.provider.side_effect = [[], self.provider.return_value]
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.side_effect = [
            self._search("news"),
            self._search("AMD press releases"),
            {"tool_calls": [], "content": "Answer"},
        ]
        output = Mock()
        chat = Conversation(llm, "system", output=output)
        self.assertEqual(chat.ask("latest news"), "Answer")
        self.assertEqual(self.provider.call_count, 2)
        output.tool_activity.assert_any_call("Searching the web", "AMD press releases")
        output.tool_activity.assert_any_call("Search results", "0 raw, 0 accepted")
        self.assertIn(self.url, output.write_secondary_activity.call_args.args[0])

    def test_duplicate_search_uses_a_round_and_sources_are_unique(self):
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.side_effect = [
            self._search("AMD news"),
            self._search(" amd   NEWS "),
            *[self._search(f"AMD chips {i}") for i in range(2, SEARCH_MAX_ROUNDS)],
            {"tool_calls": [], "content": "Answer"},
        ]
        output = Mock()
        chat = Conversation(llm, "system", output=output)
        self.assertEqual(chat.ask("latest news"), "Answer")
        self.assertEqual(self.provider.call_count, SEARCH_MAX_ROUNDS - 1)
        self.assertIsNone(llm.chat.call_args.kwargs["tools"])
        sources = [
            call.kwargs["url"]
            for call in output.write_secondary_activity.call_args_list
            if "url" in call.kwargs
        ]
        self.assertEqual(sources, [self.url])

    def test_empty_search_limit(self):
        self.provider.return_value = []
        llm = Mock(model="test", thinking_enabled=False)
        llm.chat.side_effect = [self._search(f"news {i}") for i in range(SEARCH_MAX_ROUNDS)]
        chat = Conversation(llm, "system", output=Mock())
        self.assertIn("couldn't find", chat.ask("latest news"))
        self.assertEqual(self.provider.call_count, SEARCH_MAX_ROUNDS)

    def test_block_workspace_calls_during_and_after_search(self):
        llm = Mock(model="test", thinking_enabled=False)
        chat = Conversation(llm, "system", output=Mock())
        delete = Mock()
        delete.function.name = "delete_file"
        mixed = self._search("news")
        mixed["tool_calls"].append(delete)
        llm.chat.side_effect = [
            mixed,
            self._search("news"),
            {"tool_calls": [delete], "assistant_message": {}},
        ]
        self.assertIn("separately", chat.ask("search and delete"))
        self.provider.assert_not_called()
        self.assertIn("separate request", chat.ask("news"))
        self.assertIsNone(chat.pending_user_command)
        self.provider.assert_called_once()

    def test_protocol_relative_source(self):
        self.provider.return_value = [{"href": "//example.org/news", "body": "News"}]
        self.assertEqual(search_web("news")["results"][0]["url"], self.url)
