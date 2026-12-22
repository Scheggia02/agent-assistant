import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.audio.wake import WakeListener
from agent_assistant.interfaces.cli import _talk
from agent_assistant.interfaces.input_resolver import InputType, resolve_input
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation


class ConsoleVoiceTests(unittest.TestCase):
    def test_all_voice_aliases_use_the_terminal(self):
        for command in ("/v", "/voice", "/talk"):
            self.assertEqual(resolve_input(command), (InputType.TALK, ""))

    def test_enter_submits_and_ctrl_c_discards(self):
        for action in ("", KeyboardInterrupt()):
            with (
                self.subTest(action=action),
                patch("agent_assistant.audio.recorder.sd.InputStream") as stream,
                patch.object(Terminal, "session") as session,
            ):
                app = Mock(audio_recorder=AudioRecorder(4))

                def record(action=action, stream=stream):
                    stream.call_args.kwargs["callback"](np.ones((128, 1)), 128, None, None)
                    if action:
                        raise action

                    return ""

                session.return_value.prompt.side_effect = record
                _talk(app)
                app.output.cue.assert_called_once_with("ready")
                stream.return_value.close.assert_called_once()
                if action:
                    app.submit_voice.assert_not_called()
                else:
                    self.assertEqual(len(app.submit_voice.call_args.args[0]), 128)

    @patch("agent_assistant.interfaces.terminal.sd.play")
    def test_distinct_audio_cues_and_fallback(self, play):
        terminal = Terminal(sounds=True)
        for sound in ("ready", "sent", "error"):
            terminal.cue(sound)

        ready, sent, error = (call.args[0] for call in play.call_args_list)
        self.assertFalse(np.array_equal(ready, sent))
        self.assertEqual(len(error), 2 * len(ready))
        play.side_effect = OSError("no device")
        terminal.cue("ready")
        self.assertFalse(terminal.sounds)


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        from agent_assistant.interfaces.desktop import Desktop, DesktopOutput

        self.output = DesktopOutput()
        self.app = Application(output=self.output)
        self.addCleanup(self.app.stop)
        self.app.audio_recorder = AudioRecorder(3)
        self.app.conversation = Conversation(
            Mock(model="test", thinking_enabled=False), "prompt", output=self.output
        )
        self.app.speech_synthesizer = Mock(playback=PlaybackReference())
        self.app.wake_listener = WakeListener(self.app.audio_recorder, Mock())
        self.view = Desktop(self.output, compact=False)
        self.view._setup(self.app)
        self.addCleanup(self.view.overlay.close)
        self.addCleanup(self.view.chat.close)
        self.addCleanup(self.view.timer.stop)

    def test_desktop_model_switch_uses_installed_names_and_recovers_on_failure(self):
        from agent_assistant.llm.ollama_client import OllamaClient

        with patch("agent_assistant.llm.ollama_client.Client") as factory:
            client = factory.return_value
            client.show.return_value.capabilities = ["completion"]
            client.list.return_value.models = [Mock(model="local:latest"), Mock(model="embed")]
            self.app.conversation = Conversation(OllamaClient(""), "system")
            self.app.refresh_models()
            self.view.chat.model.clear()
            self.view.chat.model.addItems(self.app.models)

            for name in ("local", "embed"):
                if name == "embed":
                    client.show.return_value.capabilities = ["embedding"]

                self.view._select(model=name)
                if self.view.settings:
                    self.view.settings.exception(timeout=2)

                self.view._poll()
                self.assertEqual(self.view.chat.model.currentText(), "local:latest")
                self.assertEqual(self.view.chat.model.count(), 2)
                self.assertEqual(self.app.preferences.model, "local:latest")

            self.assertEqual(self.view.last_state, State.ERROR)
            self.assertFalse(self.view.chat.busy)
            client.chat.assert_not_called()

    def test_gui_sends_and_clears(self):
        chat = self.view.chat
        self.app.conversation.llm.chat.return_value = {"content": "Hello there.", "tool_calls": []}
        chat.entry.setText("Hello")
        chat.action.click()
        if self.app.current_turn:
            self.app.current_turn.result(2)

        self.view._poll()
        self.assertEqual(chat.history.toPlainText().count("Hello there."), 1)
        self.assertEqual(len(self.app.conversation.history), 2)
        chat.clear.click()
        self.assertFalse(self.app.conversation.history)
        self.assertEqual(chat.history.toPlainText(), "")

    def test_hands_free_request_and_answer_preview(self):
        self.view._show(True)
        overlay = self.view.overlay
        self.app.current_turn = job = Future()
        with self.output.status(State.TRANSCRIBING):
            self.output.transcription("Explain 2 * 3")

        with self.output.status(State.THINKING):
            self.view._poll()
            self.assertEqual(overlay.context_title, "You asked")
            self.assertEqual(overlay.context_detail, "Explain 2 * 3")
            self.output.begin_reply("Iris", False)
            self.output.write("Two groups of three. " + "More detail. " * 20)
            self.view._poll()
            self.assertTrue(overlay.context_detail.endswith("More detail."))

        job.set_result(None)
        self.view._poll()
        self.assertEqual(overlay.state, State.COMPLETED)
        self.assertTrue(overlay.context_detail.startswith("Two groups of three."))
        self.assertLessEqual(len(overlay.context_detail), 70)
        self.view.preview_until = -1
        self.view._poll()
        self.assertEqual(overlay.state, State.IDLE)
        self.assertEqual(overlay.context_detail, "")

    def _request_write(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("agent_assistant.tools.file_operations_tool.WORKSPACE", root))
        path = root / "notes.txt"
        path.write_text("before")
        function = SimpleNamespace(
            name="write_file", arguments={"path": path.name, "content": "<secret> & more"}
        )
        self.app.conversation.llm.chat.return_value = {
            "assistant_message": {},
            "tool_calls": [SimpleNamespace(function=function)],
        }
        self.app.speech_synthesizer.render.return_value = None
        self.app.submit_text("Replace my notes").result(2)
        self.view._poll()
        self.assertEqual(self.view.last_state, State.AWAITING_CONFIRMATION)
        self.assertEqual(path.read_text(), "before")
        return path

    def test_overlay_can_approve_once_without_speaking_the_code_or_content(self):
        self.view._show(True)
        path = self._request_write()
        panel = self.view.overlay.confirmation
        self.view.preview_until = 0
        self.view._poll()
        self.assertTrue(panel.isVisible())
        self.assertIn("<secret> & more", panel.details.toPlainText())
        self.app.speech_synthesizer.render.assert_called_once_with(
            'Shall I replace the contents of "notes.txt"?'
        )
        self.assertNotIn("/confirm", self.view.chat.history.toPlainText())
        panel.approve.click()
        panel.approve.click()
        self.app.current_turn.result(2)
        self.view._poll()
        self.assertEqual(path.read_text(), "<secret> & more")
        self.assertIsNone(self.app.conversation.pending_command)
        self.assertFalse(panel.isVisible())
        self.assertIn("Write file", self.view.chat.history.toPlainText())
        self.app.conversation.llm.chat.assert_called_once()

    def test_confirmation_survives_view_switch_and_rejection(self):
        path = self._request_write()
        self.assertTrue(self.view.chat.confirmation.isVisible())
        self.view._show(True)
        self.assertTrue(self.view.overlay.confirmation.isVisible())
        self.view._show(False)
        self.view.chat.confirmation.reject.click()
        self.app.current_turn.result(2)
        self.view._poll()
        self.assertFalse(self.view.chat.confirmation.isVisible())
        self.assertIsNone(self.app.conversation.pending_command)
        self.assertEqual(path.read_text(), "before")
        self.app.conversation.llm.chat.assert_called_once()

    def test_hands_free_input_cannot_replace_the_pending_decision(self):
        path = self._request_write()
        self.assertIsNone(self.app._wake_turn(np.ones(100)))
        self.view._poll()
        self.assertTrue(self.view.chat.confirmation.isVisible())
        self.assertEqual(path.read_text(), "before")

    def test_reset_invalidates_displayed_approval(self):
        path = self._request_write()
        self.view._reset()
        self.view.chat.confirmation.approve.click()
        self.view._poll()
        self.assertFalse(self.view.chat.confirmation.isVisible())
        self.assertEqual(path.read_text(), "before")

    def test_tool_activity_is_display_only_and_can_be_stopped(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.view._show(True)
        self.app.current_turn = job = Future()
        self.output.tool_activity("Calculator", "2 * 3")
        self.view._poll()
        overlay = self.view.overlay
        self.assertEqual(overlay.state, State.EXECUTING_TOOL)
        self.assertEqual(overlay.context_title, "Calculator")
        self.assertEqual(overlay.context_detail, "2 * 3")
        self.assertFalse(self.app.conversation.history)
        self.assertIn("Calculator", self.view.chat.history.toPlainText())

        QTest.mouseClick(overlay, Qt.MouseButton.LeftButton)
        self.assertTrue(self.app._cancelled.is_set())
        job.set_result(None)
        self.view._poll()
        self.assertEqual(overlay.state, State.IDLE)
        self.assertEqual(overlay.context_detail, "")

    def test_finished_preview_opens_chat_and_resets_on_next_turn(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.view._show(True)
        self.app.current_turn = job = Future()
        self.output.begin_reply("Iris", False)
        self.output.write("First turn")
        job.set_result(None)
        self.view._poll()
        QTest.mouseClick(self.view.overlay, Qt.MouseButton.LeftButton)
        self.assertTrue(self.view.chat.isVisible())
        self.view._show(True)
        self.assertEqual(self.view.overlay.state, State.IDLE)

        self.app.current_turn = job = Future()
        with self.output.status(State.TRANSCRIBING):
            self.output.transcription("Question two")

        self.output.begin_reply("Iris", False)
        self.output.write("Second turn")
        job.set_result(None)
        self.view._poll()
        self.assertEqual(self.view.overlay.context_detail, "Second turn")

    def test_overlay_stays_on_screen_near_each_corner(self):
        from PySide6.QtCore import QRect

        from agent_assistant.interfaces.overlay import (
            ATTENTION_SIZE,
            COMPACT_SIZE,
            EXPANDED_SIZE,
            _placement,
        )

        area = QRect(-1280, 0, 1280, 720)
        for x in (area.left(), area.right() - COMPACT_SIZE[0] + 1):
            for y in (area.top(), area.bottom() - COMPACT_SIZE[1] + 1):
                anchor = QRect(x, y, *COMPACT_SIZE)
                compact = _placement(anchor, COMPACT_SIZE, area)

                for size in (EXPANDED_SIZE, ATTENTION_SIZE):
                    expanded = _placement(anchor, size, area)
                    self.assertTrue(area.contains(expanded))
                    self.assertEqual(_placement(expanded, COMPACT_SIZE, area), compact)

    def test_switch_views_during_turn(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QTextEdit

        self.app.current_turn = job = Future()
        self.view.chat.overlay.click()
        self.assertTrue(self.view.overlay.isVisible())
        self.assertTrue(self.view.overlay.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertEqual(self.view.overlay.findChildren(QTextEdit), [])
        self.assertFalse(self.app.wake_listener.active)
        self.output.begin_reply("Jarvis", False)
        self.output.write("One <b>two</b>")
        self.view._poll()
        self.view._show(False)
        self.assertIs(self.app.current_turn, job)
        self.assertTrue(self.view.chat.isVisible())
        self.assertIn("One <b>two</b>", self.view.chat.history.toPlainText())
        self.view._stop()
        self.assertTrue(self.app._cancelled.is_set())
        job.set_result(None)
        self.view._poll()

    def test_audio_levels_and_states(self):
        view = self.view
        view._show(True)
        self.assertTrue(self.app.tts_enabled)
        playback = self.app.speech_synthesizer.playback
        playback.begin_prepared(np.ones(1600, dtype=np.float32) * 0.05, 16000)
        playback.position = 800
        view._poll()
        self.assertEqual(view.overlay.state, State.SPEAKING)
        self.assertGreater(view.overlay.levels[-1], 0)
        playback.end()
        self.app.wake_listener.recording_level = 0.3
        view._poll()
        self.assertEqual(view.overlay.state, State.RECORDING)
        self.assertEqual(view.overlay.levels[-1], 0.3)
        self.app.wake_listener.recording_level = None
        self.view._mode(0)
        self.assertEqual(view.overlay.state, State.MUTED)
        for state in State:
            view.overlay.display(state, "Jarvis", 0.5)
            self.assertFalse(view.overlay.grab().isNull())

    def test_overlay_layout_is_automatic_and_session_only(self):
        from agent_assistant.interfaces.overlay import COMPACT_SIZE, EXPANDED_SIZE

        self.app.remember(tts_enabled=False)
        with patch.object(self.app, "remember") as remember:
            self.view._show(True)
            self.assertTrue(self.app.tts_enabled)
            overlay = self.view.overlay
            overlay.move(120, 110)
            self.view._show(False)
            overlay.display(State.THINKING)
            self.assertEqual(overlay.size().toTuple(), EXPANDED_SIZE)
            overlay.display(State.IDLE)
            self.assertEqual(overlay.size().toTuple(), COMPACT_SIZE)
            self.view._show(True)
            self.assertEqual(overlay.pos().toTuple(), (120, 110))
            remember.assert_not_called()

        self.assertFalse(self.app.preferences.tts_enabled)

    def test_real_overlay_manual_capture_and_stop(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.view._show(True)
        with (
            patch("agent_assistant.audio.recorder.sd.InputStream") as stream,
            patch.object(self.app, "submit_voice") as submit,
        ):
            mic = self.view.overlay.mic_button
            QTest.mousePress(mic, Qt.MouseButton.LeftButton)
            self.assertTrue(self.view.hold.active)
            stream.call_args.kwargs["callback"](np.ones((128, 1)), 128, None, None)
            QTest.mouseRelease(mic, Qt.MouseButton.LeftButton)
            submit.assert_called_once()
            self.assertFalse(self.view.hold.active)
            self.assertFalse(self.app.wake_listener.active)

    def test_voice_turn_reaches_chat_and_speech(self):
        from ollama import ChatResponse

        from agent_assistant.llm.ollama_client import OllamaClient

        with patch("agent_assistant.llm.ollama_client.Client") as factory:
            client = factory.return_value
            client.show.return_value.capabilities = ["completion"]
            client.chat.return_value = iter(
                [ChatResponse(message={"role": "assistant", "content": "Hello."}, done=True)]
            )
            self.app.conversation = Conversation(OllamaClient("test"), "system")
            self.app.speech_recognizer = Mock()
            self.app.speech_recognizer.transcribe.return_value = "Hello"
            self.view._show(True)
            self.app.speech_synthesizer = Mock(engine="kokoro", playback=PlaybackReference())
            self.app.speech_synthesizer.render.return_value = None
            self.app.tts_enabled = True
            self.app.submit_voice(np.ones(4800)).result(2)
            self.view._poll()
            self.assertEqual(self.view.overlay.context_title, "Answer")
            self.assertEqual(self.view.overlay.context_detail, "Hello.")
            self.app.speech_synthesizer.render.assert_called_once_with("Hello.")
            self.assertEqual(self.app.conversation.history[-1]["content"], "Hello.")
