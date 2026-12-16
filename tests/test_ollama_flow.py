import os
import unittest
from io import StringIO
from runpy import run_path
from unittest.mock import patch

from ollama import ChatResponse, ResponseError

from agent_assistant import config
from agent_assistant.conversation import Conversation
from agent_assistant.main import main
from agent_assistant.ollama_client import OllamaClient


class OllamaFlowTests(unittest.TestCase):
    def setUp(self):
        self.llm = OllamaClient("test-model")
        self.addCleanup(self.llm.client.close)
        self.chat = self.enterContext(patch.object(self.llm.client, "chat"))
        self.conversation = Conversation(self.llm, "Be concise.")

    def test_host_default_and_override(self):
        with patch.dict(os.environ, clear=True):
            defaults = run_path(config.__file__)
            self.assertEqual(defaults["OLLAMA_HOST"], "http://127.0.0.1:11434")
            os.environ["OLLAMA_HOST"] = "http://localhost:12345"
            custom = run_path(config.__file__)
            self.assertEqual(custom["OLLAMA_HOST"], "http://localhost:12345")

    def test_failed_turn_preserves_error_and_prior_history_on_retry(self):
        error = ResponseError("Model missing", 404)
        self.chat.side_effect = [
            ChatResponse(message={"role": "assistant", "content": " First answer "}),
            error,
            ChatResponse(message={"role": "assistant", "content": "Second answer"}),
        ]
        self.assertEqual(self.conversation.ask("First"), "First answer")
        history = self.conversation.messages.copy()
        with self.assertRaises(ResponseError) as caught:
            self.conversation.ask("Failed")
        self.assertIs(caught.exception, error)
        self.assertEqual(self.conversation.messages, history)
        self.assertEqual(self.conversation.ask("Retry"), "Second answer")
        self.chat.assert_called_with(
            model="test-model",
            stream=False,
            keep_alive="30m",
            think=False,
            options={"num_ctx": 4096, "num_thread": 10},
            messages=[*history, {"role": "user", "content": "Retry"}],
        )

    def test_empty_replies_do_not_enter_history(self):
        history = self.conversation.messages.copy()
        for content in (None, "", "   "):
            with self.subTest(content=content):
                self.chat.return_value = ChatResponse(
                    message={"role": "assistant", "content": content}
                )
                with self.assertRaisesRegex(ValueError, "empty"):
                    self.conversation.ask("Hello")
                self.assertEqual(self.conversation.messages, history)

    def test_cli_reports_failure_and_accepts_retry(self):
        with (
            patch("agent_assistant.main.SpeechRecognizer"),
            patch("builtins.input", side_effect=["Hello", "Retry", "/quit"]),
            patch.object(
                OllamaClient, "chat", side_effect=[ConnectionError("Offline"), "OK"]
            ),
            patch("sys.stdout", new_callable=StringIO) as output,
        ):
            main()
        self.assertNotIn("Connected", output.getvalue())
        self.assertIn("Offline", output.getvalue())
        self.assertIn("Assistant: OK", output.getvalue())
