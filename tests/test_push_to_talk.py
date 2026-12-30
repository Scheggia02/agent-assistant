import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np
from ollama import ChatResponse

from agent_assistant.audio.config import SPEECH_HZ
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.interfaces.push_to_talk import HoldToTalk
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.llm.reply import Reply, SpeechStream


class PushToTalkTests(unittest.TestCase):
    def setUp(self):
        self.stream = self.enterContext(patch("agent_assistant.audio.recorder.sd.InputStream"))
        self.app = Mock(audio_recorder=AudioRecorder(8))
        self.app.wake_listener.active = False
        self.hold = HoldToTalk(self.app)

    def capture(self):
        data = np.ones((4800, 1), dtype=np.float32)
        self.stream.call_args.kwargs["callback"](data, len(data), None, None)
        data[:] = 0

    def test_press_interrupts_and_release_submits_once(self):
        self.hold.press()
        self.app.interrupt.assert_called_once()
        self.capture()
        self.assertGreater(self.hold.recording.level, 0)
        self.hold.release(send=True)
        self.hold.release(send=True)
        self.app.submit_voice.assert_called_once()
        self.assertTrue(self.app.submit_voice.call_args.args[0].all())
        self.assertEqual(self.hold.recording.level, 0)

    def test_hold_beyond_five_seconds_and_autorepeat(self):
        self.hold.press()
        self.hold.press()
        for _ in range(60):
            self.capture()
        self.hold.release(send=True)
        self.stream.assert_called_once()
        self.stream.return_value.close.assert_called_once()
        audio = self.app.submit_voice.call_args.args[0]
        self.assertEqual(audio.size, SPEECH_HZ * 6)
        self.assertEqual(audio.dtype, np.float32)

    def test_discard_and_restore_listener(self):
        self.app.wake_listener.active = True
        self.hold.press()
        self.capture()
        self.hold.release(send=False)
        self.app.submit_voice.assert_not_called()
        self.app.wake_listener.start.assert_called_once()
        self.stream.return_value.close.assert_called_once()

    def test_cancellation_before_recording_does_not_open_microphone(self):
        self.hold.release(send=False)
        self.stream.assert_not_called()
        self.app.wake_listener.start.assert_not_called()

    def test_failed_start_restores_only_previous_listener(self):
        self.app.wake_listener.active = True
        self.stream.return_value.start.side_effect = OSError("No mic")
        self.hold.press()
        self.app.output.error.assert_called_once()
        self.app.wake_listener.start.assert_called_once()
        self.assertFalse(self.hold.active)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        client = self.enterContext(patch("agent_assistant.llm.ollama_client.Client"))
        self.chat = client.return_value.chat
        client.return_value.show.return_value.capabilities = ["completion"]
        self.conversation = Conversation(OllamaClient("test"), "system")

    def test_speaks_before_end_and_preserves_history(self):
        started = Event()
        speaker = Mock()
        speaker.render.side_effect = lambda text: started.set()

        def chunks():
            for part in ["It's 3.", "14. ", "Second", " sentence"]:
                if part == "Second":
                    self.assertTrue(started.wait(2))
                yield ChatResponse(message={"role": "assistant", "content": part})

        self.chat.return_value = chunks()
        speech = SpeechStream(speaker, self.enterContext(ThreadPoolExecutor(1)))
        Reply(conversation=self.conversation, question="Hello", speech=speech, stop=Event()).run()
        self.assertTrue(self.chat.call_args.kwargs["stream"])
        self.assertEqual(
            speaker.render.call_args_list, [call("It's 3.14."), call("Second sentence")]
        )
        self.assertEqual(self.conversation.history[-1]["content"], "It's 3.14. Second sentence")

    def test_failed_stream_does_not_commit_partial_reply(self):
        def chunks():
            yield ChatResponse(message={"role": "assistant", "content": "Partial"})
            raise ConnectionError

        self.chat.return_value = chunks()
        with self.assertRaises(ConnectionError):
            speech = SpeechStream(Mock(), self.enterContext(ThreadPoolExecutor(1)))
            Reply(conversation=self.conversation, question="Hi", speech=speech, stop=Event()).run()
        self.assertEqual(self.conversation.history, [])
