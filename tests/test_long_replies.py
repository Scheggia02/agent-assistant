import unittest
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from threading import Event
from unittest.mock import Mock, patch

from ollama import ChatResponse

from agent_assistant.config import OLLAMA_OPTIONS
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.llm.reply import Reply, SpeechStream
from agent_assistant.speech.pocket import split_text


class LongReplyTests(unittest.TestCase):
    def test_rolls_complete_pairs_only_after_success(self):
        llm = Mock()
        conversation = Conversation(llm, "persona")
        llm.chat.return_value = {"content": "old " * OLLAMA_OPTIONS["num_ctx"], "tool_calls": []}
        conversation.ask("old question")
        llm.chat.return_value = {"content": "recent answer", "tool_calls": []}
        conversation.ask("recent question")
        history = conversation.history.copy()
        llm.chat.side_effect = [ConnectionError(), {"content": "OK", "tool_calls": []}]
        with self.assertRaises(ConnectionError):
            conversation.ask("retry")

        self.assertEqual(conversation.history, history)
        conversation.ask("retry")
        messages = llm.chat.call_args.args[0]
        self.assertTrue(messages[0]["content"].startswith("persona\n\nCurrent date"))
        self.assertEqual(
            [m["content"] for m in messages[1:]],
            ["recent question", "recent answer", "retry"],
        )
        self.assertEqual(
            [m["content"] for m in conversation.history],
            ["recent question", "recent answer", "retry", "OK"],
        )

    def test_length_notice_is_not_spoken(self):
        response = ChatResponse(
            message={"role": "assistant", "content": "partial"},
            done=True,
            done_reason="length",
        )
        chunks = []
        with (
            patch("agent_assistant.llm.ollama_client.Client") as client,
            patch("sys.stderr", new_callable=StringIO) as errors,
        ):
            client.return_value.chat.return_value = iter([response])
            client.return_value.show.return_value.capabilities = ["completion"]
            OllamaClient("test").chat([], on_text=chunks.append)

        self.assertEqual(chunks, ["partial"])
        self.assertIn("token limit", errors.getvalue())

    def test_split_without_losing_words(self):
        words = " ".join(str(i) for i in range(62))
        parts = list(split_text(words, lambda x: len(x.split()) <= 50))
        self.assertEqual(" ".join(parts), words)
        self.assertTrue(all(len(p.split()) <= 50 for p in parts))
        data = "0123456789" * 25
        self.assertEqual("".join(split_text(data, lambda x: len(x) <= 50)), data)

    @patch("agent_assistant.llm.reply.ReplyPlayback")
    def test_audio_parts_queue_before_next_render(self, playback):
        output = playback.return_value
        speaker = Mock(engine="pocket")

        def parts(text):
            yield "first", 24000
            output.enqueue.assert_called_once_with("first", 24000)
            yield "second", 24000

        speaker.pocket_parts.side_effect = parts
        chat = Mock()
        chat.ask.return_value = "A long sentence."
        with patch("sys.stdout", new_callable=StringIO):
            speech = SpeechStream(speaker, self.enterContext(ThreadPoolExecutor(1)))
            Reply(conversation=chat, question="Hi", speech=speech, stop=Event()).run()

        self.assertEqual(output.enqueue.call_count, 2)
