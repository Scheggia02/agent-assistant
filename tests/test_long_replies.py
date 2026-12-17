import unittest
from io import StringIO
from unittest.mock import Mock, patch

from ollama import ChatResponse

from agent_assistant.config import OLLAMA_OPTIONS
from agent_assistant.conversation import Conversation
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.pocket import split_text
from agent_assistant.spoken_reply import spoken_reply


class LongReplyTests(unittest.TestCase):
    def test_rolls_complete_pairs_only_after_success(self):
        llm = Mock()
        conversation = Conversation(llm, "persona")
        llm.chat.return_value = "old " * OLLAMA_OPTIONS["num_ctx"]
        conversation.ask("old question")
        llm.chat.return_value = "recent answer"
        conversation.ask("recent question")
        history = conversation.messages.copy()
        llm.chat.side_effect = [ConnectionError(), "OK"]
        with self.assertRaises(ConnectionError):
            conversation.ask("retry")
        self.assertEqual(conversation.messages, history)
        conversation.ask("retry", on_text_event=Mock())
        self.assertEqual(
            [m["content"] for m in llm.chat.call_args.args[0]],
            ["persona", "recent question", "recent answer", "retry"],
        )
        self.assertEqual(len(conversation.messages), 5)

    def test_length_notice_is_not_spoken(self):
        client = OllamaClient("test")
        self.addCleanup(client.client.close)
        response = ChatResponse(
            message={"role": "assistant", "content": "partial"},
            done=True,
            done_reason="length",
        )
        chunks = []
        with (
            patch.object(client.client, "chat", return_value=iter([response])),
            patch("sys.stderr", new_callable=StringIO) as errors,
        ):
            client.chat([], chunks.append)
        self.assertEqual(chunks, ["partial"])
        self.assertIn("token limit", errors.getvalue())

    def test_split_without_losing_words(self):
        words = " ".join(str(i) for i in range(62))
        parts = list(split_text(words, lambda x: len(x.split()) <= 50))
        self.assertEqual(" ".join(parts), words)
        self.assertTrue(all(len(p.split()) <= 50 for p in parts))
        data = "0123456789" * 25
        self.assertEqual("".join(split_text(data, lambda x: len(x) <= 50)), data)

    @patch("agent_assistant.spoken_reply.ReplyPlayback")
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
            spoken_reply(chat, "Hi", speaker)
        self.assertEqual(output.enqueue.call_count, 2)
