import os
import unittest
from io import StringIO
from unittest.mock import Mock, patch

from agent_assistant.conversation import Conversation
from agent_assistant.terminal import status, stream_reply


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(patch("sys.stdout", new_callable=StringIO))
        self.output.isatty = lambda: True
        self.enterContext(patch.dict(os.environ, TERM="xterm", NO_COLOR=""))
        self.chat = Conversation(Mock(), "Hello")

    def test_streams_before_return_without_repeating_answer(self):
        def generate(messages, on_text_event):
            self.assertEqual(self.output.getvalue(), "\033[90mAgent is thinking...\033[0m")
            on_text_event("Hi")
            self.assertTrue(self.output.getvalue().endswith("\r\033[2KAssistant: Hi"))
            on_text_event(" there.")
            return "Hi there."

        self.chat.llm.chat.side_effect = generate
        chunks = []
        stream_reply(self.chat, "Hey", chunks.append)
        self.assertEqual(chunks, ["Hi", " there."])
        self.assertEqual(self.output.getvalue().split("\033[2K")[-1], "Assistant: Hi there.\n")
        self.assertEqual(self.chat.messages[-1]["content"], "Hi there.")

    def test_cleanup_on_failure_or_interrupt(self):
        for message in ("Transcribing...", "Agent is thinking..."):
            with self.assertRaises(KeyboardInterrupt), status(message):
                self.assertTrue(self.output.getvalue().endswith(message + "\033[0m"))
                raise KeyboardInterrupt
            self.assertTrue(self.output.getvalue().endswith("\r\033[2K"))

    def test_redirected_output_and_single_response(self):
        self.output.isatty = lambda: False
        self.chat.llm.chat.return_value = "Hi."
        with status("Transcribing..."):
            pass
        stream_reply(self.chat, "Hey")
        self.assertEqual(self.output.getvalue(), "Assistant: Hi.\n")
