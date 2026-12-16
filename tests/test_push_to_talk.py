import unittest
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np
from ollama import ChatResponse

from agent_assistant.audio import AudioRecorder
from agent_assistant.conversation import Conversation
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.spoken_reply import spoken_reply


class PushToTalkTests(unittest.TestCase):
    def setUp(self):
        tk = self.enterContext(patch.dict("sys.modules", tkinter=Mock()))
        self.window = tk["tkinter"].Tk.return_value
        self.stream = self.enterContext(
            patch("agent_assistant.push_to_talk.sd.InputStream")
        )
        self.events = {}
        tk["tkinter"].Label.return_value.bind.side_effect = self.events.__setitem__
        self.received = []
        from concurrent.futures import Future

        pool = self.enterContext(
            patch("agent_assistant.push_to_talk.ThreadPoolExecutor")
        )

        def submit(fn, audio):
            result = Future()
            result.set_result(fn(audio))
            return result

        pool.return_value.__enter__.return_value.submit.side_effect = submit

        def receive(audio):
            self.received.append(audio)

        self.receive = receive
        self.window.bind.side_effect = self.events.__setitem__

    def run_events(self, *events):
        def simulate():
            for event in events:
                if event == "audio":
                    data = np.ones((4800, 1), dtype=np.float32)
                    self.stream.call_args.kwargs["callback"](
                        data, len(data), None, None
                    )
                    data[:] = 0
                elif event == "idle":
                    self.window.after_idle.call_args.args[0]()
                elif event == "done":
                    self.window.after.call_args.args[1]()
                else:
                    self.events[event](None)

        self.window.mainloop.side_effect = simulate
        voice_window(AudioRecorder(8), self.receive)
        return self.received[-1] if self.received else np.array([])

    def test_two_turns_one_window_and_busy_guard(self):
        self.run_events(
            "<ButtonPress-1>",
            "audio",
            "<ButtonRelease-1>",
            "<KeyPress-space>",
            "done",
            "<KeyPress-space>",
            "audio",
            "audio",
            "<KeyRelease-space>",
            "idle",
            "<Escape>",
        )
        self.assertEqual([x.size for x in self.received], [4800, 9600])
        self.assertEqual(self.stream.call_count, 2)
        self.window.destroy.assert_called_once()

    def test_hold_beyond_five_seconds_and_autorepeat(self):
        press, release = "<KeyPress-space>", "<KeyRelease-space>"
        audio = self.run_events(
            press, "audio", release, press, *(["audio"] * 59), release, "idle"
        )
        self.stream.assert_called_once()
        self.window.after_cancel.assert_called_once()
        self.stream.return_value.close.assert_called_once()
        self.assertEqual(len(audio), 48000 * 6)
        self.assertTrue(audio.all())

    def test_focus_loss_or_escape_discards_audio(self):
        for event in ("<FocusOut>", "<Escape>"):
            self.assertEqual(
                self.run_events("<KeyPress-space>", "audio", event).size, 0
            )
        self.assertEqual(self.stream.return_value.close.call_count, 2)

    def test_cancellation_before_recording_does_not_open_microphone(self):
        self.assertFalse(self.run_events("<Escape>").size)
        self.stream.assert_not_called()


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.llm = OllamaClient("test")
        self.addCleanup(self.llm.client.close)
        self.chat = self.enterContext(patch.object(self.llm.client, "chat"))
        self.conversation = Conversation(self.llm, "system")

    def test_speaks_before_end_and_preserves_history(self):
        started = Event()
        speaker = Mock()
        speaker.speak.side_effect = lambda text: started.set()

        def chunks():
            for part in ["It's 3.", "14. ", "Second", " sentence"]:
                if part == "Second":
                    self.assertTrue(started.wait(2))
                yield ChatResponse(message={"role": "assistant", "content": part})

        self.chat.return_value = chunks()
        spoken_reply(self.conversation, "Hello", speaker)
        self.assertTrue(self.chat.call_args.kwargs["stream"])
        self.assertEqual(
            speaker.speak.call_args_list, [call("It's 3.14."), call("Second sentence")]
        )
        self.assertEqual(
            self.conversation.messages[-1]["content"], "It's 3.14. Second sentence"
        )

    def test_failed_stream_does_not_commit_partial_reply(self):
        def chunks():
            yield ChatResponse(message={"role": "assistant", "content": "Partial"})
            raise ConnectionError

        self.chat.return_value = chunks()
        with self.assertRaises(ConnectionError):
            spoken_reply(self.conversation, "Hi", Mock())
        self.assertEqual(len(self.conversation.messages), 1)
