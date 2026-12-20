import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np
from ollama import ChatResponse

from agent_assistant.audio import AudioRecorder
from agent_assistant.conversation import Conversation
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.reply import Reply, SpeechStream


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
        self.interrupt = Mock()
        self.pending = Mock()
        self.pending.done.return_value = False

        def receive(audio):
            self.received.append(audio)
            return self.pending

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
        voice_window(AudioRecorder(8), self.receive, self.interrupt)
        return self.received[-1] if self.received else np.array([])

    def test_space_interrupts_outstanding_mouse_reply(self):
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
        self.assertEqual(self.interrupt.call_count, 3)  # two presses and exit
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
        client = self.enterContext(patch("agent_assistant.ollama_client.Client"))
        self.chat = client.return_value.chat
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
        self.assertEqual(
            self.conversation.user_promps[-1]["content"], "It's 3.14. Second sentence"
        )

    def test_failed_stream_does_not_commit_partial_reply(self):
        def chunks():
            yield ChatResponse(message={"role": "assistant", "content": "Partial"})
            raise ConnectionError

        self.chat.return_value = chunks()
        with self.assertRaises(ConnectionError):
            speech = SpeechStream(Mock(), self.enterContext(ThreadPoolExecutor(1)))
            Reply(conversation=self.conversation, question="Hi", speech=speech, stop=Event()).run()
        self.assertEqual(self.conversation.user_promps, [])
