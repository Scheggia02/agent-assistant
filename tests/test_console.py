import unittest
from threading import Event, Timer
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio.recorder import AudioRecorder, find_microphone
from agent_assistant.interfaces.cli import run_console
from agent_assistant.llm.conversation import Conversation


class ConsoleTests(unittest.TestCase):
    @patch("agent_assistant.audio.recorder.sd.query_devices")
    def test_mic_lists_only_inputs_with_active_marker(self, query):
        query.return_value = [
            {"index": 2, "name": "Speakers", "max_input_channels": 0},
            {"index": 7, "name": "USB Mic", "max_input_channels": 1},
            {"index": 9, "name": "Headset", "max_input_channels": 2},
        ]
        app = Application()
        self.addCleanup(app.stop)
        app.audio_recorder = AudioRecorder(7)
        with patch("builtins.print") as output:
            app.microphone("")

        self.assertEqual(output.call_count, 2)
        output.assert_any_call("* 7  USB Mic")
        output.assert_any_call("  9  Headset")

    def test_mic_names_are_unambiguous_and_survive_id_changes(self):
        devices = {0: "USB", 7: "Headset", 8: "USB Microphone"}
        self.assertEqual(find_microphone(devices, "USB"), 0)
        self.assertEqual(find_microphone(devices, "micro"), 8)
        self.assertEqual(find_microphone(devices, "USB Microphone", saved_id=7), 8)
        for query in ("u", "6", "missing"):
            with self.assertRaises(ValueError):
                find_microphone(devices, query)

        with self.assertRaises(ValueError):
            find_microphone(devices, "Head", saved_id=7)

    def test_tts_setting_and_voice_defaults(self):
        app = Application()
        self.addCleanup(app.stop)
        app.wake_listener = Mock(active=False)
        app.audio_recorder = Mock(device=0)
        app.conversation = Mock()
        self.assertFalse(app.tts_enabled)
        with (
            patch("agent_assistant.interfaces.cli._talk"),
            patch("builtins.print") as output,
        ):
            for command, expected in [
                ("/tts ON", True),
                ("/tts", True),
                ("/tts invalid", True),
                ("/tts off", False),
                ("/v", True),
                ("/tts off", False),
                ("/wake", True),
                ("/mute", True),
                ("/reset", True),
            ]:
                with patch("agent_assistant.interfaces.cli.Terminal.session") as session:
                    session.return_value.prompt.side_effect = [command, "/q"]
                    run_console(app)

                self.assertEqual(app.tts_enabled, expected, command)

            output.assert_any_call("Spoken replies on.")
            output.assert_any_call("Use /tts, /tts on or /tts off.")

    def test_typing_enter_and_next_prompt_during_playback(self):
        app = Application()
        llm = Mock()
        llm.chat.side_effect = [
            {"content": text, "tool_calls": []} for text in ("First.", "Second.", "Third.")
        ]
        app.conversation = Conversation(llm, "system")
        app.speech_synthesizer = Mock(engine="kokoro")
        app.speech_synthesizer.render.return_value = (np.ones(256), 16000)
        started, aborted = Event(), Event()

        def commands():
            yield "/tts on"
            yield "one"
            self.assertTrue(started.wait(2))
            yield ""
            self.assertTrue(aborted.wait(2))
            self.assertTrue(app.tts_enabled)
            started.clear()
            aborted.clear()
            yield "two"
            self.assertTrue(started.wait(2))
            started.clear()
            yield "three"
            self.assertTrue(aborted.wait(2))
            self.assertTrue(started.wait(2))
            aborted.clear()
            yield "/tts off"
            self.assertTrue(aborted.wait(2))
            yield "/q"

        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("agent_assistant.audio.playback.sd.OutputStream") as stream,
        ):
            session.return_value.prompt.side_effect = commands()

            def start():
                # Simulate a finite clip if playback accidentally becomes synchronous.
                timer = Timer(3, stream.call_args.kwargs["finished_callback"])
                self.addCleanup(timer.cancel)
                timer.start()
                started.set()

            stream.return_value.start.side_effect = start
            stream.return_value.abort.side_effect = aborted.set
            try:
                run_console(app)
            finally:
                app.skip_audio()
                app.stop()

        self.assertEqual(stream.return_value.abort.call_count, 3)
        self.assertEqual(
            [message["content"] for message in app.conversation.history],
            ["one", "First.", "two", "Second.", "three", "Third."],
        )

    def test_commands_and_prompt_preserve_arguments(self):
        app = Mock(spec=Application)
        commands = [
            " /WAKE ",
            "/V",
            "/live",
            "/mic USB Mic",
            "Keep  this Case",
            "/unknown text",
            "/exit",
        ]
        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("builtins.print"),
        ):
            session.return_value.prompt.side_effect = commands
            run_console(app)

        app.start_wake.assert_called_once_with()
        app.start_live.assert_called_once_with()
        app.microphone.assert_called_once_with("USB Mic")
        app.push_to_talk.assert_called_once()
        self.assertEqual(
            [call.args[0] for call in app.submit_text.call_args_list],
            ["Keep  this Case", "/unknown text"],
        )

    def test_invalid_commands_do_not_change_state_or_reach_ollama(self):
        app = Mock(spec=Application)
        commands = ["/wake 7", "/voice 2", "/live 2", "/reset extra", "/quit later", "/q"]
        with (
            patch("agent_assistant.interfaces.cli.Terminal.session") as session,
            patch("builtins.print"),
        ):
            session.return_value.prompt.side_effect = commands
            run_console(app)

        self.assertEqual(app.method_calls, [])

    def test_shutdown_drains_voice_before_closing_client(self):
        app = Application()
        events = []
        with (
            patch("agent_assistant.application.OllamaClient") as client,
            patch("agent_assistant.application.whisper_backend", return_value="CPU"),
            patch("agent_assistant.application.AudioRecorder"),
            patch("agent_assistant.application.SpeechRecognizer"),
            patch("agent_assistant.application.SpeechSynthesizer"),
            patch("agent_assistant.application.WakeListener") as wake,
        ):
            client.return_value.close.side_effect = lambda: events.append("close")
            wake.return_value.mute.side_effect = lambda: events.append("mute")
            try:
                app.start()
                stop = app._cancelled

                def finish():
                    if stop.wait(2):
                        events.append("interrupted")

                app._worker.submit(finish)
            finally:
                app.stop()

            app.stop()

        self.assertEqual(events, ["mute", "interrupted", "close"])
