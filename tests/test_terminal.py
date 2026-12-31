import os
import re
import unittest
from io import StringIO
from unittest.mock import Mock, patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.reply import Reply


class PromptTests(unittest.TestCase):
    def test_submit_multiline_and_empty_input(self):
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            session = Terminal.session("You: ")
            for typed, expected in [
                ("one\r", "one"),
                ("one\ntwo\r", "one\ntwo"),
                ("\x1b[200~one\ntwo\x1b[201~\r", "one\ntwo"),
                ("\r", ""),
            ]:
                with self.subTest(typed=typed):
                    keys.send_text(typed)
                    self.assertEqual(session.prompt(), expected)


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(patch("sys.stdout", new_callable=StringIO))
        self.output.isatty = lambda: True
        self.enterContext(patch.dict(os.environ, TERM="xterm", NO_COLOR=""))
        self.chat = Conversation(Mock(thinking_enabled=False), "Hello")

    def visible_text(self):
        # Ignore color codes, the erased status line and the terminal-width separator.
        text = self.output.getvalue().split("\033[2K")[-1]
        return re.sub(r"\x1b\[[0-9;]*m", "", text).rstrip("─\n")

    def assert_reply(self, expected):
        label, separator, reply = self.visible_text().partition(":")
        self.assertTrue(label and separator)
        self.assertEqual(reply.strip(), expected)

    def test_streams_before_return_without_repeating_answer(self):
        def generate(messages, *, on_text, stop):
            self.assertIn("Agent is thinking...", self.visible_text())
            on_text("Hi")
            self.assert_reply("Hi")
            on_text(" there.")
            return {"content": "Hi there.", "tool_calls": []}

        self.chat.llm.chat.side_effect = generate
        self.chat.llm.thinking_enabled = True
        Reply(conversation=self.chat, assistant_name="Iris", question="Hey").run()
        self.assertIn("Iris (Thinking):", self.visible_text())
        self.assertEqual(self.chat.history[0]["content"], "Hey")
        self.assert_reply("Hi there.")
        self.assertEqual(self.chat.history[-1]["content"], "Hi there.")

    def test_streamed_math_keeps_its_original_source(self):
        chunks = [r"Use \(x", r"^2\) and ", r"\[\frac{a}{b}\]"]

        def generate(messages, *, on_text, stop):
            for chunk in chunks:
                on_text(chunk)
            return {"content": "".join(chunks), "tool_calls": []}

        self.chat.llm.chat.side_effect = generate
        Reply(conversation=self.chat, question="Show the formulas").run()
        self.assert_reply("".join(chunks))

    def test_cleanup_on_failure_or_interrupt(self):
        for message in ("Transcribing...", "Agent is thinking..."):
            with self.assertRaises(KeyboardInterrupt), Terminal().status(message):
                self.assertTrue(self.output.getvalue().endswith(message + "\033[0m"))
                raise KeyboardInterrupt

            self.assertTrue(self.output.getvalue().endswith("\r\033[2K"))

    def test_redirected_output_and_single_response(self):
        self.output.isatty = lambda: False
        self.chat.llm.chat.return_value = {"content": "Hi.", "tool_calls": []}
        with Terminal().status("Transcribing..."):
            pass

        Reply(conversation=self.chat, question="Hey").run()
        self.assertNotIn("\033", self.output.getvalue())
        self.assertNotIn("thinking", self.output.getvalue())
        self.assertNotIn("Transcribing", self.output.getvalue())
        self.assert_reply("Hi.")
