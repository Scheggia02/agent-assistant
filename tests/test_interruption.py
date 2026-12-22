import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from ollama import ChatResponse

from agent_assistant.application import Application
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.audio.wake import WakeListener
from agent_assistant.interfaces.cli import main
from agent_assistant.llm.conversation import Conversation
from agent_assistant.llm.ollama_client import OllamaClient
from agent_assistant.llm.reply import Reply, SpeechStream
from agent_assistant.speech.synthesizer import SpeechSynthesizer


class InterruptionTests(unittest.TestCase):
    def test_delayed_echo_is_removed_without_erasing_second_voice(self):
        ref = PlaybackReference()
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 0.05, 12000).astype(np.float32)
        voice = rng.integers(-800, 800, size=1280, dtype=np.int16)
        ref.begin(samples, 16000)
        ref.position = 10000
        echo = ((samples[7300:8580] + 0.4 * samples[7260:8540]) * 32767).astype(np.int16)
        mixed = voice + echo
        self.assertLess(np.std(ref.suppress(echo)), 20)
        self.assertLess(np.std(ref.suppress(mixed) - voice), 60)
        np.testing.assert_array_equal(ref.suppress(voice), voice)
        ref.end()
        self.assertIs(ref.suppress(mixed), mixed)

    def test_wake_detector_uses_filtered_pcm_during_playback(self):
        ref = PlaybackReference()
        rng = np.random.default_rng(8)
        samples = rng.normal(0, 0.03, 6000).astype(np.float32)
        ref.begin(samples, 16000)
        ref.position = 6000
        wake = WakeListener(Mock(), Mock(), playback=ref)
        wake.detector = Mock()
        wake.detector.predict.return_value = False
        pcm = (samples[4000:5280] * 32767).astype(np.int16)
        wake._stream = Mock(return_value=nullcontext())
        wake._frames = Mock(return_value=[(samples, pcm)])
        self.assertFalse(wake._wait())
        self.assertLess(np.std(wake.detector.predict.call_args.args[0]), 2)
        ref.end()
        self.assertFalse(wake._wait())
        self.assertIs(wake.detector.predict.call_args.args[0], pcm)

    def test_playback_reference_released_on_output_error(self):
        with patch("agent_assistant.speech.synthesizer.PocketEngine"):
            speaker = SpeechSynthesizer(engine="pocket")

        with (
            patch.object(speaker, "_pocket", return_value=(np.ones(22050), 22050)),
            patch("agent_assistant.audio.playback.sd.OutputStream") as stream,
            self.assertRaisesRegex(OSError, "no output"),
        ):
            stream.return_value.start.side_effect = OSError("no output")
            speaker.speak("test", stop=Event())

        stream.return_value.close.assert_called_once()
        self.assertFalse(speaker.playback.active)

    @patch("agent_assistant.speech.synthesizer.sd.OutputStream")
    def test_active_playback_aborts(self, output):
        stop = Event()
        started = Event()
        stream = output.return_value
        stream.start.side_effect = started.set
        with patch("agent_assistant.speech.synthesizer.PocketEngine"):
            speaker = SpeechSynthesizer(engine="pocket")

        speaker.render = Mock(return_value=(np.ones(512), 22050))
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(speaker.speak, "Test", stop=stop)
            try:
                self.assertTrue(started.wait(2))
                data = np.zeros((128, 1))
                output.call_args.kwargs["callback"](data, 128, None, None)
                self.assertTrue(data.all())
            finally:
                stop.set()

            result.result(2)

        stream.abort.assert_called_once()

    @patch("agent_assistant.speech.synthesizer.sd.OutputStream")
    def test_cancel_during_render_never_starts_playback(self, output):
        with patch("agent_assistant.speech.synthesizer.PocketEngine"):
            speaker = SpeechSynthesizer(engine="pocket")

        stop = Event()

        def render(text):
            stop.set()
            return np.ones(512), 22050

        with patch.object(speaker, "_pocket", render):
            speaker.speak("Hello.", stop=stop)

        output.assert_not_called()

    def test_spoken_request_replaces_a_pending_cli_request(self):
        app = Application()
        self.addCleanup(app.stop)
        app.conversation = Conversation(Mock(), "system")
        app.audio_recorder = AudioRecorder(3)
        app.speech_recognizer = Mock()
        app.speech_recognizer.transcribe.return_value = "replacement"
        started = Event()

        def chat(messages, *, on_text, stop):
            if messages[-1]["content"] == "typed":
                started.set()
                self.assertTrue(stop.wait(2))
                return {"content": "discarded", "tool_calls": []}

            return {"content": "complete", "tool_calls": []}

        app.conversation.llm.chat.side_effect = chat
        typed = app.submit_text("typed", background_audio=True)
        self.assertTrue(started.wait(2))
        self.assertTrue(app.turn_pending())
        voice = app.submit_voice(np.ones(4800), speech_confirmed=True)
        self.assertEqual(typed.result(2), "")
        voice.result(2)
        self.assertFalse(app.turn_pending())
        self.assertEqual(
            [message["content"] for message in app.conversation.history],
            ["replacement", "complete"],
        )

    def test_cancel_after_final_chunk_discards_the_turn(self):
        stop = Event()
        conversation = Conversation(Mock(), "system")

        def generate(messages, *, on_text, stop):
            on_text("Last chunk")
            stop.set()
            return {"content": "Last chunk", "tool_calls": []}

        conversation.llm.chat.side_effect = generate
        reply = Reply(conversation=conversation, question="Hi", stop=stop)
        self.assertEqual(reply.run(), "")
        self.assertEqual(conversation.history, [])

    def test_skipping_audio_keeps_the_text_reply(self):
        speaker = Mock()
        speech = SpeechStream(speaker, self.enterContext(ThreadPoolExecutor(1)))
        conversation = Conversation(Mock(), "system")

        def generate(messages, *, on_text, stop):
            on_text("Partial")
            speech.stop.set()
            on_text(" answer.")
            return {"content": "Partial answer.", "tool_calls": []}

        conversation.llm.chat.side_effect = generate
        reply = Reply(conversation=conversation, question="Hi", speech=speech, stop=Event())
        self.assertEqual(reply.run(), "Partial answer.")
        self.assertEqual(conversation.history[-1]["content"], "Partial answer.")
        speaker.render.assert_not_called()

    def test_interrupt_closes_stream_and_skips_queued_sentences(self):
        stop, started, closed = Event(), Event(), Event()
        speaker = Mock()

        def render(text):
            started.set()
            self.assertTrue(stop.wait(2))

        def chunks():
            try:
                yield ChatResponse(message={"role": "assistant", "content": "One. Two. "})
                self.assertTrue(started.wait(2))
                stop.set()
                yield ChatResponse(message={"role": "assistant", "content": "Three."})
                self.fail("stream kept generating")
            finally:
                closed.set()

        speaker.render.side_effect = render
        with patch("agent_assistant.llm.ollama_client.Client") as client:
            client.return_value.chat.return_value = chunks()
            client.return_value.show.return_value.capabilities = ["completion"]
            conversation = Conversation(OllamaClient("test"), "system")
            speech = SpeechStream(speaker, self.enterContext(ThreadPoolExecutor(1)), stop)
            reply = Reply(conversation=conversation, question="Hello", speech=speech, stop=stop)
            self.assertEqual(reply.run(), "")

        self.assertTrue(closed.is_set())
        speaker.render.assert_called_once_with("One.")
        self.assertEqual(conversation.history, [])

    def test_wake_listener_interrupts_before_each_cue(self):
        actions = []
        wake = WakeListener(
            Mock(),
            lambda audio: actions.append("submit"),
            lambda: actions.append("interrupt"),
        )
        wake.detector = Mock()
        wake._wait = Mock(side_effect=[True, True, False])
        wake._cue = lambda: actions.append("cue")
        wake._capture = lambda: np.ones(16)
        wake._listen()
        self.assertEqual(actions, ["interrupt", "cue", "submit"] * 2)

    def test_second_wake_interrupts_before_recording_next_request(self):
        started = Event()
        calls = []
        recognizer = Mock()
        recognizer.transcribe.side_effect = ["first", "next"]

        def reply(turn):
            calls.append(turn.question)
            if turn.question == "first":
                started.set()
                turn.stop.wait(2)

        def commands():
            if not factory.return_value.start.called:
                return "/wake"

            if calls:
                return "/quit"

            listener = factory.return_value
            listener.stop.is_set.return_value = False
            send, interrupt = factory.call_args.args[1:]
            first = send(np.ones(16))
            self.assertTrue(started.wait(1))
            self.assertFalse(first.done())
            interrupt()
            first.result(1)
            send(np.ones(16)).result(1)
            return "/quit"

        with (
            patch("agent_assistant.application.OllamaClient"),
            patch("agent_assistant.application.AudioRecorder"),
            patch("agent_assistant.application.WakeListener") as factory,
            patch.object(Reply, "run", reply),
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
        ):
            session.return_value.prompt.side_effect = commands
            with (
                patch("agent_assistant.application.SpeechRecognizer", return_value=recognizer),
                patch("agent_assistant.application.SpeechSynthesizer"),
            ):
                main(preferences_path=None)

        self.assertEqual(calls, ["first", "next"])
