import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from agent_assistant.application import Application
from agent_assistant.audio.config import INPUT_HZ, SPEECH_HZ
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import AudioRecorder
from agent_assistant.audio.wake import WakeListener
from agent_assistant.interfaces.output import AssistantState as State
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm.conversation import Conversation


class ConsoleVoiceTests(unittest.TestCase):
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
        self.app.wake_listener = WakeListener(
            self.app.audio_recorder, stop_playback_audio=self.app.skip_audio, send=Mock()
        )
        self.view = Desktop(self.output, compact=False)
        self.view._setup(self.app)
        self.addCleanup(self.view.overlay.close)
        self.addCleanup(self.view.chat.close)
        self.addCleanup(self.view.timer.stop)

    def test_voice_lab_previews_a_draft_then_saves_only_on_request(self):
        from agent_assistant.interfaces.voice_lab import VoiceLab
        from agent_assistant.speech.synthesizer import SpeechSynthesizer

        inventory = {"pocket": ["alba"], "kokoro": ["am_onyx", "am_fenrir", "am_echo"]}
        speaker = self.app.speech_synthesizer = SpeechSynthesizer()
        with patch("agent_assistant.interfaces.voice_lab.installed_voices", return_value=inventory):
            lab = VoiceLab(self.view.settings, self.app)
        self.assertFalse(lab.voices[1].isEnabled())
        lab.engine.setCurrentIndex(lab.engine.findData("kokoro"))
        lab.voices[1].setCurrentIndex(lab.voices[1].findData("am_fenrir"))
        lab.weights[0].setValue(70)
        lab.weights[1].setValue(30)
        lab.effect.setCurrentIndex(lab.effect.findData("G"))
        lab.intensity.setValue(60)
        lab.speed.setValue(98)
        with patch.object(lab.speaker, "speak") as speak:
            lab.preview.click()
            lab.voice_task.result(2)
            lab._check_task_completion()
            speak.assert_called_once_with(lab.line.text(), stop=lab.preview_stop)
        self.assertIsNone(self.app.preferences.voices)
        self.assertEqual((speaker.engine, speaker.effect), ("pocket", "C"))
        self.assertEqual(lab.speaker.intensity, 60)
        self.assertEqual(lab.speaker._blend, (("am_onyx", 0.7), ("am_fenrir", 0.3)))
        self.app.conversation.llm.chat.assert_not_called()
        lab.save.click()
        lab.voice_task.result(2)
        lab._check_task_completion()
        self.assertEqual((speaker.engine, speaker.effect, speaker.speed), ("kokoro", "G", 0.98))
        self.assertEqual(speaker.intensity, 60)
        self.assertEqual(self.app.preferences.voices, {"jarvis": lab._read_settings()})

    def test_voice_lab_stop_and_cancel_preserve_original_voice(self):
        from agent_assistant.interfaces.voice_lab import VoiceLab

        inventory = {"pocket": ["alba"], "kokoro": []}
        with patch("agent_assistant.interfaces.voice_lab.installed_voices", return_value=inventory):
            lab = VoiceLab(self.view.settings, self.app)
        with patch.object(self.app, "submit_speech_task", side_effect=lambda task: Future()):
            lab.preview.click()
            self.assertEqual(lab.preview.text(), "Stop")
            lab.preview.click()
            self.assertTrue(lab.preview_stop.is_set())
            lab.voice_task.set_result(None)
            lab._check_task_completion()
            self.assertTrue(lab.save.isEnabled())
            lab.preview.click()
            self.assertFalse(lab.preview_stop.is_set())
            lab.reject()
            self.assertTrue(lab.preview_stop.is_set())
        self.assertIsNone(self.app.preferences.voices)

    def test_voice_lab_pauses_and_restores_hands_free_listening(self):
        from agent_assistant.interfaces.voice_lab import VoiceLab

        listener = self.app.wake_listener
        listener.live = True
        listener.thread = Mock()
        listener.thread.is_alive.return_value = True
        with (
            patch(
                "agent_assistant.interfaces.voice_lab.installed_voices",
                return_value={"pocket": ["alba"]},
            ),
            patch.object(listener, "start") as resume,
            patch.object(
                VoiceLab, "exec", side_effect=lambda: self.assertFalse(listener.active)
            ) as show,
        ):
            self.view.settings.voice_lab.click()
            show.assert_called_once()
            resume.assert_called_once()
            self.assertTrue(listener.live)

    def test_desktop_model_switch_uses_installed_names_and_recovers_on_failure(self):
        from agent_assistant.llm.ollama_client import OllamaClient

        with patch("agent_assistant.llm.ollama_client.Client") as factory:
            client = factory.return_value
            client.show.return_value.capabilities = ["completion"]
            client.list.return_value.models = [Mock(model="local:latest"), Mock(model="embed")]
            self.app.conversation = Conversation(OllamaClient(""), "system")
            self.app.refresh_models()
            self.view.settings.model.clear()
            self.view.settings.model.addItems(self.app.models)

            for name in ("local", "embed"):
                if name == "embed":
                    client.show.return_value.capabilities = ["embedding"]

                self.view._select(model=name)
                if self.view.selection_job:
                    self.view.selection_job.exception(timeout=2)

                self.view._poll()
                self.assertEqual(self.view.settings.model.currentText(), "local:latest")
                self.assertEqual(self.view.settings.model.count(), 2)
                self.assertEqual(self.app.preferences.model, "local:latest")

            self.assertEqual(self.view.last_state, State.ERROR)
            self.assertFalse(self.view.chat.busy)
            client.chat.assert_not_called()

    def test_markdown_and_math_render_before_reply_finishes(self):
        from PySide6.QtGui import QFont, QTextCharFormat

        from agent_assistant.interfaces.math_renderer import render_equation

        chat = self.view.chat
        chat.history.add_message("You", "Question")
        self.output.begin_reply("Jarvis", False)
        self.output.write(r"**Proof** with \(x")
        self.view._drain()
        document = chat.history.document()
        self.assertEqual(document.find("Proof").charFormat().fontWeight(), QFont.Weight.Bold)
        self.assertNotIn("\ufffc", document.toPlainText())

        with patch(
            "agent_assistant.interfaces.formatting.render_equation", wraps=render_equation
        ) as render:
            self.output.write(r"^2\)")
            self.view._drain()
            equation = document.find("\ufffc").charFormat()
            self.assertTrue(equation.isImageFormat())
            self.assertEqual(
                equation.verticalAlignment(), QTextCharFormat.VerticalAlignment.AlignMiddle
            )

            chat.history.setTextCursor(document.find("Proof"))
            self.output.write(" and **more**")
            self.view._drain()
            self.assertEqual(chat.history.textCursor().selectedText(), "Proof")
            render.assert_called_once()

        self.output.write_secondary_activity("Source")
        self.output.separator()
        self.view._drain()
        self.assertEqual(
            document.toPlainText().splitlines(),
            ["You", "Question", "Jarvis", "Proof with \ufffc and more", "Source"],
        )

    def test_transcript_retains_reply_sources_until_new_chat(self):
        history = self.view.chat.history
        history.add_message("Iris")
        history.append_reply_chunk("**Proof** with $x")
        history.append_reply_chunk("^2$.")
        history.add_activity("Source")
        history.add_message("Iris")
        history.append_reply_chunk("Next answer")
        history.finish_reply()
        self.assertEqual(
            list(history.reply_sources.values()), ["**Proof** with $x^2$.", "Next answer"]
        )

        self.view._reset()
        self.assertFalse(history.reply_sources)
        self.assertEqual(history.toPlainText(), "")

    def test_copy_single_equation_in_either_selection_direction(self):
        from PySide6.QtGui import QTextCursor

        history = self.view.chat.history
        history.add_message("Iris")
        history.append_reply_chunk(r"Given $x^2$, evaluate \[\frac{a+b}{c+d}\]")
        history.finish_reply()
        document = history.document()
        equation = document.find("\ufffc")
        for latex in ("x^2", r"\frac{a+b}{c+d}"):
            history.setTextCursor(equation)
            self.assertEqual(history.createMimeDataFromSelection().text(), latex)
            reverse = QTextCursor(equation)
            reverse.setPosition(equation.selectionEnd())
            reverse.setPosition(equation.selectionStart(), QTextCursor.MoveMode.KeepAnchor)
            history.setTextCursor(reverse)
            self.assertEqual(history.createMimeDataFromSelection().text(), latex)
            equation = document.find("\ufffc", equation)

        history.setTextCursor(document.find("Given"))
        self.assertEqual(history.createMimeDataFromSelection().text(), "Given")

    def test_copy_passage_replaces_only_selected_equations(self):
        from PySide6.QtGui import QTextCursor

        history = self.view.chat.history
        history.add_message("Iris")
        history.append_reply_chunk(
            r"Skip $a$. **Given** 🌍 $x^2$ and \(\sqrt{y}\), evaluate "
            r"\[\frac{x^2}{y}\] End. Skip $b$."
        )
        history.finish_reply()
        document = history.document()
        original = document.toPlainText()
        selection = document.find("End.")
        selection.setPosition(selection.selectionEnd())
        selection.setPosition(
            document.find("Given").selectionStart(), QTextCursor.MoveMode.KeepAnchor
        )
        history.setTextCursor(selection)

        copied = history.createMimeDataFromSelection()
        self.assertEqual(
            copied.text(), "Given 🌍 x^2 and \\sqrt{y}, evaluate\n\\frac{x^2}{y}\nEnd."
        )
        self.assertEqual(document.toPlainText(), original)
        self.assertEqual(history.textCursor().selectedText(), selection.selectedText())

    def test_partial_emphasis_never_flashes_a_horizontal_rule(self):
        history = self.view.chat.history
        history.add_message("Iris")
        for token in ("*", "**", "Hello", "***", "\n\n___", "World___"):
            history.append_reply_chunk(token)
            self.assertNotIn("<hr", history.document().toHtml())
        self.assertEqual(history.toPlainText().splitlines(), ["Iris", "Hello", "World"])

    def test_streamed_dividers_do_not_duplicate_or_hide_the_first_paragraph(self):
        history = self.view.chat.history
        history.add_message("Iris")
        document = history.document()
        for token in ("---\n", "\n**First**", "\n\n---"):
            history.append_reply_chunk(token)
            self.assertEqual(document.toHtml().count("<hr"), 1)
        history.append_reply_chunk("\n\nSecond\n\n---")
        self.assertEqual(document.toHtml().count("<hr"), 2)
        history.finish_reply()
        self.assertEqual(document.toHtml().count("<hr"), 3)
        self.assertIn("First", document.toPlainText())
        self.assertIn("Second", document.toPlainText())

    def test_equations_gain_pixels_without_growing_on_high_density_displays(self):
        from agent_assistant.interfaces.math_renderer import render_equation

        for ratio in (1.0, 1.5, 2.0):
            image = render_equation(
                r"\frac{x^2}{y}", inline=True, font_size=16, color="#ffffff", pixel_ratio=ratio
            )
            self.assertEqual(image.devicePixelRatio(), ratio)
            if ratio == 1.0:
                original = image.size()
            self.assertAlmostEqual(image.width(), original.width() * ratio, delta=1)
            self.assertAlmostEqual(image.height(), original.height() * ratio, delta=1)

    def test_new_reply_excludes_interrupted_text(self):
        self.output.begin_reply("Iris", False)
        self.output.write("Unfinished")
        self.output.begin_reply("Iris", False)
        self.output.write("Next answer")
        self.output.separator()
        self.view._drain()
        self.assertEqual(
            self.view.chat.history.toPlainText().splitlines(),
            ["Iris", "Unfinished", "Iris", "Next answer"],
        )

    def test_open_code_fence_keeps_equations_literal_while_streaming(self):
        self.output.begin_reply("Iris", False)
        self.output.write("Example\n\n```tex\n$x$\n")
        self.view._drain()
        history = self.view.chat.history
        self.assertIn("$x$", history.toPlainText())
        self.assertNotIn("\ufffc", history.toPlainText())
        self.output.write("```\n\nRendered $x$")
        self.view._drain()
        self.assertIn("$x$", history.toPlainText())
        self.assertTrue(history.toPlainText().endswith("Rendered \ufffc"))

    def test_inline_math_replaces_only_the_current_reply_placeholders(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QTextDocument

        chat = self.view.chat
        chat.history.add_message("You", "MATHPLACEHOLDER0END $x$")
        self.output.begin_reply("Iris", False)
        self.output.write(r"**Proof** with $x^2$ and \(x")
        self.output.write(r"^3\), code `$x$`.")
        self.output.separator()
        self.view._drain()

        # Qt represents each embedded image with one object replacement character.
        document = chat.history.document()
        self.assertEqual(
            document.toPlainText().splitlines(),
            ["You", "MATHPLACEHOLDER0END $x$", "Iris", "Proof with \ufffc and \ufffc, code $x$."],
        )
        image_format = document.find("\ufffc").charFormat().toImageFormat()
        image = document.resource(
            QTextDocument.ResourceType.ImageResource, QUrl(image_format.name())
        )
        self.assertFalse(image.isNull())
        self.assertTrue(
            any(
                image.pixelColor(x, y).alpha()
                for x in range(image.width())
                for y in range(image.height())
            )
        )

    def test_display_math_is_centered_in_separate_blocks(self):
        from PySide6.QtCore import Qt

        self.output.begin_reply("Iris", False)
        self.output.write(r"First \[\frac{x}{y}\] then $$\int_0^1 x^2 dx$$")
        self.output.separator()
        self.view._drain()

        document = self.view.chat.history.document()
        self.assertEqual(
            document.toPlainText().splitlines(), ["Iris", "First", "\ufffc", "then", "\ufffc"]
        )
        for index in (2, 4):
            block = document.findBlockByNumber(index)
            self.assertEqual(block.blockFormat().alignment(), Qt.AlignmentFlag.AlignHCenter)

    def test_malformed_math_keeps_its_source_and_next_equation_renders(self):
        self.output.begin_reply("Iris", False)
        self.output.write(r"\(\frac{1}\) then $x$")
        self.output.separator()
        self.view._drain()
        self.assertEqual(self.view.chat.history.toPlainText(), "Iris\n\\frac{1} then \ufffc")

    def test_gui_sends_and_clears(self):
        chat = self.view.chat
        self.app.conversation.llm.chat.return_value = {"content": "Hello there.", "tool_calls": []}
        chat.entry.setPlainText("Hello")
        chat.action.click()
        if self.app.current_turn:
            self.app.current_turn.result(2)

        self.view._poll()
        self.assertEqual(chat.history.toPlainText().count("Hello there."), 1)
        self.assertEqual(len(self.app.conversation.history), 2)
        chat.clear.click()
        self.assertFalse(self.app.conversation.history)
        self.assertEqual(chat.history.toPlainText(), "")

    def test_overlay_sends_with_enter_or_arrow_without_touching_chat_draft(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        view = self.view
        overlay = view.overlay
        self.app.tts_enabled = True
        view.chat.entry.setPlainText("Longer question in progress")
        view._show(True)
        self.app.conversation.llm.chat.return_value = {"content": "Hello.", "tool_calls": []}
        self.app.speech_synthesizer.render.return_value = None

        for question in ("First question", "Follow up"):
            overlay.keyboard_button.click()
            overlay.entry.setPlainText("   ")
            self.assertFalse(overlay.send_button.isEnabled())
            QTest.keyClick(overlay.entry, Qt.Key.Key_Return)
            self.assertTrue(overlay.typing)
            overlay.entry.setPlainText(f"  {question}  ")
            self.assertTrue(overlay.send_button.isEnabled())
            if question == "First question":
                QTest.keyClick(overlay.entry, Qt.Key.Key_Return)
            else:
                overlay.send_button.click()

            self.assertFalse(overlay.typing)
            self.assertFalse(overlay.entry.toPlainText())
            self.assertFalse(view.chat.isVisible())
            self.assertEqual(view.chat.entry.toPlainText(), "Longer question in progress")
            self.app.current_turn.result(2)
            view._poll()
            self.assertEqual(overlay.state, State.IDLE)
            self.assertEqual(view.chat.history.toPlainText().count(question), 1)

        self.assertEqual(len(self.app.conversation.history), 4)

    def test_overlay_shift_enter_grows_and_sends_one_multiline_message(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.view._show(True)
        overlay = self.view.overlay
        overlay.keyboard_button.click()
        overlay._finish_resize()
        initial = overlay.height()
        lines = ["First", "Second", "Third"]
        with patch.object(self.app, "submit_text") as submit:
            for index, line in enumerate(lines):
                if index:
                    QTest.keyClick(
                        overlay.entry, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier
                    )
                QTest.keyClicks(overlay.entry, line)
            self.view.qt.processEvents()
            overlay._finish_resize()
            self.assertGreater(overlay.height(), initial)
            submit.assert_not_called()
            QTest.keyClick(overlay.entry, Qt.Key.Key_Escape)
            overlay.keyboard_button.click()
            QTest.keyClick(overlay.entry, Qt.Key.Key_Return)
            submit.assert_called_once_with("\n".join(lines))
            self.assertFalse(overlay.typing)

    def test_overlay_and_voice_modes_preserve_speech_setting(self):
        with patch.object(self.app.wake_listener, "start"):
            for enabled in (False, True):
                self.app.tts_enabled = enabled
                self.view._show(True)
                self.assertEqual(self.app.tts_enabled, enabled)
                for mode in (1, 2, 0):
                    self.view._mode(mode)
                    self.assertEqual(self.app.tts_enabled, enabled)
                self.view._show(False)
                self.assertEqual(self.view.settings.speech.isChecked(), enabled)

    def test_overlay_editor_focus_and_draft_survive_collapse(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        from agent_assistant.interfaces.overlay import EXPANDED_SIZE

        view = self.view
        view._show(True)
        overlay = view.overlay
        outside = QWidget()
        self.addCleanup(outside.close)
        outside.show()
        outside.activateWindow()
        view.qt.processEvents()
        compact = overlay.geometry()
        no_focus = Qt.WindowType.WindowDoesNotAcceptFocus

        for action in ("escape", "outside", "collapse"):
            QTest.mouseClick(overlay.keyboard_button, Qt.MouseButton.LeftButton)
            view.qt.processEvents()
            overlay._finish_resize()
            self.assertEqual(overlay.size().toTuple(), EXPANDED_SIZE)
            self.assertFalse(overlay.windowHandle().flags() & no_focus)
            self.assertTrue(overlay.entry.hasFocus())
            self.assertEqual(overlay.entry.placeholderText(), f"Message {overlay.assistant_name}…")
            if action == "escape":
                QTest.keyClicks(overlay.entry, "Keep this")
                QTest.keyClick(overlay.entry, Qt.Key.Key_Escape)
            elif action == "outside":
                outside.activateWindow()
            else:
                overlay.keyboard_button.click()
            view.qt.processEvents()
            overlay._finish_resize()
            self.assertEqual(overlay.geometry(), compact)
            self.assertFalse(overlay.entry.hasFocus())
            self.assertTrue(overlay.windowHandle().flags() & no_focus)
            self.assertEqual(overlay.entry.toPlainText(), "Keep this")
            self.assertIsNone(self.app.current_turn)

    def test_overlay_draft_yields_to_voice_and_confirmation(self):
        view = self.view
        view._show(True)
        overlay = view.overlay
        overlay.keyboard_button.click()
        overlay.entry.setPlainText("Later")
        self.app.wake_listener.recording_level = 0.0
        overlay.send_button.click()  # Capture started between desktop updates.
        self.assertIsNone(self.app.current_turn)
        view._poll()
        self.assertFalse(overlay.typing)
        self.assertFalse(overlay.keyboard_button.isVisible())
        self.app.wake_listener.recording_level = None
        view._poll()
        overlay.keyboard_button.click()
        self.assertEqual(overlay.entry.toPlainText(), "Later")
        path = self._request_write()
        self.assertFalse(overlay.typing)
        self.assertTrue(overlay.confirmation.isVisible())
        overlay.keyboard_button.click()
        self.assertFalse(overlay.typing)
        self.assertEqual(overlay.entry.toPlainText(), "Later")
        self.assertEqual(path.read_text(), "before")

    def test_hands_free_request_and_answer_preview(self):
        self.view._show(True)
        self.app.tts_enabled = False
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
        self.assertGreater(len(overlay.context_detail), 70)
        self.assertEqual(overlay.context_title, "")
        self.view.preview_until = -1
        self.view._poll()
        self.assertEqual(overlay.state, State.IDLE)
        self.assertEqual(overlay.context_detail, "")

    @patch("agent_assistant.interfaces.desktop.monotonic")
    def test_silent_preview_allows_typing_before_and_after_timeout(self, clock):
        from agent_assistant.interfaces.overlay import EXPANDED_SIZE

        clock.return_value = 10
        view = self.view
        view._show(True)
        self.app.tts_enabled = False
        overlay = view.overlay
        self.app.current_turn = job = Future()
        self.output.begin_reply("Jarvis", False)
        self.output.write("First answer.")
        job.set_result(None)
        view._poll()
        overlay._finish_resize()
        self.assertEqual(overlay.size().toTuple(), EXPANDED_SIZE)
        self.assertTrue(overlay.mic_button.isVisible())
        self.assertTrue(overlay.keyboard_button.isVisible())
        overlay.keyboard_button.click()
        overlay.entry.setPlainText("Follow up")
        clock.return_value = 17.9
        view._poll()
        self.assertEqual(overlay.state, State.COMPLETED)
        clock.return_value = 18
        view._poll()
        overlay._finish_resize()
        self.assertEqual(overlay.state, State.IDLE)
        self.assertTrue(overlay.typing)
        self.assertEqual(overlay.size().toTuple(), EXPANDED_SIZE)
        with patch.object(self.app, "submit_text") as submit:
            overlay.send_button.click()
            submit.assert_called_once_with("Follow up")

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
        self.app.tts_enabled = True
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
        self.assertIsNone(self.app.conversation.pending_user_command)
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
        self.assertIsNone(self.app.conversation.pending_user_command)
        self.assertEqual(path.read_text(), "before")
        self.app.conversation.llm.chat.assert_called_once()

    def test_hands_free_input_cannot_replace_the_pending_decision(self):
        path = self._request_write()
        self.assertIsNone(self.app._submit_user_spoken_recording(np.ones(100)))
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
        self.assertTrue(self.app._turn_cancelled.is_set())
        job.set_result(None)
        self.view._poll()
        self.assertEqual(overlay.state, State.IDLE)
        self.assertEqual(overlay.context_detail, "")

    def test_overlay_previews_math_as_text_while_chat_renders_it(self):
        self.view._show(True)
        self.app.tts_enabled = False
        self.app.current_turn = job = Future()
        self.output.begin_reply("Iris", False)
        self.output.write(r"**Result** \(x")
        self.view._poll()
        self.output.write(r"*\) and `C#`")
        self.view._poll()

        self.assertEqual(self.view.overlay.context_detail, "Result x* and C#")
        self.assertIn("\ufffc", self.view.chat.history.toPlainText())
        self.output.separator()
        job.set_result(None)
        self.view._poll()
        self.assertEqual(self.view.overlay.context_detail, "Result x* and C#")

    def test_finished_preview_opens_chat_and_resets_on_next_turn(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.view._show(True)
        self.app.current_turn = job = Future()
        self.output.begin_reply("Iris", False)
        self.output.write("First turn")
        self.app.tts_enabled = False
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

        self.app.current_turn = job = Future()
        self.view.chat.overlay.click()
        self.assertTrue(self.view.overlay.isVisible())
        self.assertTrue(self.view.overlay.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertFalse(self.view.overlay.entry.isVisible())
        self.assertFalse(self.app.wake_listener.active)
        self.output.begin_reply("Jarvis", False)
        self.output.write("One <b>two</b>")
        self.view._poll()
        self.view._show(False)
        self.assertIs(self.app.current_turn, job)
        self.assertTrue(self.view.chat.isVisible())
        self.assertIn("One <b>two</b>", self.view.chat.history.toPlainText())
        self.view._stop()
        self.assertTrue(self.app._turn_cancelled.is_set())
        job.set_result(None)
        self.view._poll()

    def test_long_model_name_fits_header_without_changing_the_prompt(self):
        chat = self.view.chat
        chat.resize(chat.minimumSize())
        self.view.qt.processEvents()
        width = chat.minimumSizeHint().width()
        model = "example-very-long-model-identifier:32b-instruct-q4_K_M"
        self.app.conversation.llm.model = model
        self.view._selection()
        self.view.qt.processEvents()
        self.assertEqual(chat.minimumSizeHint().width(), width)
        self.assertIn("…", chat.model.text())
        self.assertEqual(chat.model.toolTip(), model)
        self.assertEqual(chat.entry.placeholderText(), f"Message {chat.name.text()}")
        self.assertNotIn(model, chat.name.text())
        self.assertEqual(chat.info.text(), "Info")

        chat.resize(1400, chat.height())
        self.view.qt.processEvents()
        self.assertEqual(chat.model.text(), model)
        self.app.conversation.llm.model = ""
        self.view._selection()
        self.assertEqual(chat.model.text(), "")
        self.assertEqual(chat.model.toolTip(), "")

    def test_persona_accent_follows_selection_in_both_views(self):
        from agent_assistant.interfaces.theme import PERSONA_COLORS

        view = self.view
        for key, accent in PERSONA_COLORS.items():
            view._select(persona=key)
            if view.selection_job:
                view.selection_job.result(timeout=2)
            view._poll()
            self.assertIn(accent, view.chat.status.styleSheet())
            self.assertIn(accent, view.chat.styleSheet())
            self.assertEqual(view.chat.entry.placeholderText(), f"Message {key.title()}")
            view._show(True)
            mark = view.overlay.mark
            mark.fade.setCurrentTime(mark.fade.duration())
            self.assertEqual(mark.color.name(), accent)
            view._show(False)

    @patch("agent_assistant.interfaces.activity.monotonic")
    def test_indicator_motion_matches_activity(self, clock):
        from agent_assistant.interfaces.theme import ERROR

        mark = self.view.chat.mark

        def frame(state, elapsed, *, wake=False):
            clock.return_value = elapsed
            mark.display(state, self.view.chat.accent, 0, wake)
            mark.fade.setCurrentTime(mark.fade.duration())
            return mark.grab().toImage()

        for state in (State.IDLE, State.MUTED, State.LISTENING):
            self.assertEqual(frame(state, 0), frame(state, 0.5))
        self.assertNotEqual(
            frame(State.LISTENING, 0, wake=True), frame(State.LISTENING, 1.8, wake=True)
        )
        for state in (State.THINKING, State.EXECUTING_TOOL, State.ERROR):
            self.assertNotEqual(frame(state, 0), frame(state, 0.3))
        self.assertEqual(mark.color.name(), ERROR)
        self.assertEqual(frame(State.ERROR, 1), frame(State.ERROR, 2))

    def test_audio_levels_and_states(self):
        view = self.view
        view._show(True)
        playback = self.app.speech_synthesizer.playback
        playback.begin_prepared(np.ones(1600, dtype=np.float32) * 0.05, 16000)
        playback.position = 800
        view._poll()
        self.assertEqual(view.overlay.state, State.SPEAKING)
        self.assertGreater(view.overlay.mark.levels[-1], 0)
        playback.end()
        self.app.wake_listener.recording_level = 0.3
        view._poll()
        self.assertEqual(view.overlay.state, State.RECORDING)
        self.assertEqual(view.overlay.mark.levels[-1], 0.3)
        self.app.wake_listener.recording_level = None
        self.view._mode(0)
        self.assertEqual(view.overlay.state, State.MUTED)
        for state in State:
            view.overlay.display(state, "Jarvis", 0.5)
            self.assertFalse(view.overlay.grab().isNull())

    def test_overlay_layout_is_automatic_and_session_only(self):
        from agent_assistant.interfaces.overlay import COMPACT_SIZE, EXPANDED_SIZE

        self.app.tts_enabled = False
        self.app.remember(tts_enabled=False)
        with patch.object(self.app, "remember") as remember:
            self.view._show(True)
            self.assertFalse(self.app.tts_enabled)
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
            self.assertEqual(self.view.overlay.state, State.IDLE)
            self.assertEqual(self.view.preview_until, 0)
            self.app.speech_synthesizer.render.assert_called_once_with("Hello.")
            self.assertEqual(self.app.conversation.history[-1]["content"], "Hello.")
            self.app.stop()  # Unload while the Ollama client is still mocked.

    def test_thinking_and_context_follow_selected_model(self):
        from agent_assistant.llm.ollama_client import OllamaClient

        chat = self.view.chat
        with patch("agent_assistant.llm.ollama_client.Client") as factory:
            info = factory.return_value.show.return_value
            info.capabilities = ["completion", "thinking"]
            info.modelinfo = {"general.architecture": "test", "test.context_length": 32768}
            llm = OllamaClient("test")
            conversation = self.app.conversation = Conversation(llm, "prompt")
            self.view._selection()
            self.view._poll()
            self.view.settings.thinking.click()
            self.assertTrue(llm.thinking_enabled)
            self.assertTrue(self.app.preferences.thinking)
            initial, limit = conversation.context_usage()
            conversation.history = [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
            used, _ = conversation.context_usage()
            self.assertGreater(used, initial)
            with patch("agent_assistant.interfaces.desktop.QToolTip.showText") as show:
                chat.info.click()
                text = show.call_args.args[1]
                self.assertIn(f"{used:,} / {limit:,}", text)
                self.assertIn("32,768", text)
            chat.clear.click()
            self.assertEqual(conversation.context_usage(), (initial, limit))

            info.capabilities = ["completion"]
            llm.set_model("other")
            self.view._selection()
            self.view._poll()
            self.assertFalse(self.view.settings.thinking.isChecked())
            self.assertFalse(self.view.settings.thinking.isEnabled())
            self.assertTrue(self.app.preferences.thinking)

    def test_mic_distinguishes_standby_from_recording_even_during_silence(self):
        view = self.view
        mic = view.chat.mic
        listener = self.app.wake_listener
        with patch.object(listener, "thread") as thread:
            thread.is_alive.return_value = True
            for live in (False, True):
                listener.live = live
                view._poll()
                standby = mic.grab().toImage()
                self.assertTrue(mic.isChecked())
                listener.recording_level = 0.0
                view._poll()
                self.assertNotEqual(mic.grab().toImage(), standby)
                self.assertTrue(mic.isChecked())
                view._show(True)
                self.assertEqual(view.overlay.state_label, "Recording")
                listener.recording_level = None
                view._poll()
                self.assertEqual(view.overlay.state_label, "Listening" if live else "Wake word")
                view._show(False)
                self.assertEqual(mic.grab().toImage(), standby)

    def test_chat_mic_toggles_and_stop_discards(self):
        chat = self.view.chat
        with (
            patch("agent_assistant.audio.recorder.sd.InputStream") as stream,
            patch.object(self.app, "submit_voice") as submit,
        ):
            chat.mic.click()
            self.assertTrue(chat.mic.isChecked())
            self.assertTrue(self.view.hold.active)
            self.assertEqual(chat.action.text(), "Stop")
            stream.call_args.kwargs["callback"](np.ones((128, 1)), 128, None, None)
            chat.action.click()
            self.assertFalse(chat.mic.isChecked())
            self.assertFalse(self.view.hold.active)
            submit.assert_not_called()

            chat.mic.click()
            samples = np.ones((INPUT_HZ // 10, 1), dtype=np.float32)
            stream.call_args.kwargs["callback"](samples, len(samples), None, None)
            chat.mic.click()
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[0].size, SPEECH_HZ // 10)
            self.assertFalse(self.view.hold.active)

    def test_stop_during_search_discards_late_results(self):
        from threading import Event

        started, finish = Event(), Event()

        def search(name, args):
            started.set()
            finish.wait(2)
            return '{"raw_count": 0, "results": []}'

        llm = self.app.conversation.llm
        function = SimpleNamespace(name="search_web", arguments={"query": "news"})
        llm.chat.return_value = {
            "assistant_message": {},
            "tool_calls": [SimpleNamespace(function=function)],
        }
        with patch("agent_assistant.llm.conversation.execute_tool", side_effect=search):
            chat = self.view.chat
            chat.entry.setPlainText("news")
            chat.action.click()
            try:
                self.assertTrue(started.wait(2))
                self.view._poll()
                chat.action.click()
                self.assertEqual(self.view.last_state, State.STOPPING)
                self.assertTrue(self.app._playback_stop.is_set())
            finally:
                finish.set()
            self.app.current_turn.result(2)
            self.view._poll()
            self.assertFalse(chat.busy)
            self.assertNotIn("Search results", chat.history.toPlainText())
            self.assertFalse(self.app.conversation.history)
            llm.chat.assert_called_once()

    def test_secondary_activity_is_dim_and_excluded_from_reply_preview(self):
        from agent_assistant.interfaces.theme import DIM, TEXT_PRIMARY

        self.output.tool_activity("Searching the web", "news")
        self.output.begin_reply("Jarvis", False)
        self.output.write("The answer")
        self.output.write_secondary_activity("\n\nWeb sources:\nExample")
        self.view._poll()
        document = self.view.chat.history.document()
        for text, color in (("Searching", DIM), ("Example", DIM), ("answer", TEXT_PRIMARY)):
            cursor = document.find(text)
            self.assertFalse(cursor.isNull())
            self.assertEqual(cursor.charFormat().foreground().color().name(), color)
        self.assertEqual(self.view.opening, "The answer")
        self.assertEqual(self.view.latest, "The answer")

    @patch("agent_assistant.audio.playback.sd.OutputStream")
    def test_chat_follow_up_interrupts_speech_and_keeps_both_turns(self, stream):
        from threading import Event

        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        playing = Event()

        def start():
            stream.call_args.kwargs["callback"](np.zeros((128, 1)), 128, None, None)
            playing.set()

        stream.return_value.start.side_effect = start
        chat = self.view.chat
        self.app.tts_enabled = True
        self.app.speech_synthesizer.render.side_effect = [(np.ones(1600), 16000), None]
        self.app.conversation.llm.chat.side_effect = [
            {"content": "First answer.", "tool_calls": []},
            {"content": "Second answer.", "tool_calls": []},
        ]
        chat.entry.setPlainText("First question")
        chat.action.click()
        self.assertTrue(playing.wait(2))
        self.view._poll()
        self.assertEqual(self.view.last_state, State.SPEAKING)
        self.assertEqual(chat.action.text(), "Stop")
        chat.entry.setPlainText("Follow up")
        self.assertEqual(chat.action.text(), "Send")
        QTest.keyClick(chat.entry, Qt.Key.Key_Return)
        self.app.current_turn.result(2)
        self.view._poll()
        stream.return_value.abort.assert_called_once()
        self.assertEqual(chat.entry.toPlainText(), "")
        self.assertEqual(
            [message["content"] for message in self.app.conversation.history],
            ["First question", "First answer.", "Follow up", "Second answer."],
        )

    def test_chat_waits_for_last_token_before_enabling_follow_up(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        chat = self.view.chat
        self.app.current_turn = job = Future()
        playback = self.app.speech_synthesizer.playback
        playback.begin_prepared(np.ones(1600), 16000)
        self.output.begin_reply("Jarvis", False)
        self.output.write("First sentence.")
        self.view._poll()
        with patch.object(self.app, "submit_text") as submit:
            chat.entry.setPlainText("Next question")
            self.assertEqual(chat.action.text(), "Stop")
            QTest.keyClick(chat.entry, Qt.Key.Key_Return)
            submit.assert_not_called()
            self.output.write(" Last sentence.")
            self.output.separator()
            self.view._poll()
            self.assertEqual(chat.action.text(), "Send")
            chat.action.click()
            submit.assert_called_once_with("Next question")
        playback.end()
        job.set_result(None)

    def test_stop_press_cannot_send_a_waiting_draft_on_release(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        chat = self.view.chat
        with patch("agent_assistant.audio.recorder.sd.InputStream"):
            chat.entry.setPlainText("unfinished")
            chat.mic.click()
            QTest.mousePress(chat.action, Qt.MouseButton.LeftButton)
            self.assertFalse(self.view.hold.active)
            self.assertEqual(chat.action.text(), "Send")
            QTest.mouseRelease(chat.action, Qt.MouseButton.LeftButton)
            self.assertEqual(chat.entry.toPlainText(), "unfinished")
            self.assertIsNone(self.app.current_turn)

    def test_live_and_wake_controls_discard_speech_before_submission(self):
        from threading import Event

        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        listener = self.app.wake_listener
        listener.speech_detector = Mock()
        listener.speech_detector.predict.return_value = 1.0
        listener.wake_detector = Mock()
        listener._wait_for_wake_phrase = Mock(return_value=True)
        listener._play_wake_tone = Mock()
        recording = Event()

        def frames(stream):
            for _ in range(2):
                yield np.ones(3840), np.ones(1280)
            recording.set()
            listener.stop_requested.wait(2)

        chat, overlay = self.view.chat, self.view.overlay
        controls = {
            "mic": chat.mic.click,
            "stop": chat.action.click,
            "escape": lambda: QTest.keyClick(chat, Qt.Key.Key_Escape),
            "overlay mic": overlay.mic_button.click,
            "overlay center": lambda: QTest.mouseClick(overlay, Qt.MouseButton.LeftButton),
        }
        with (
            patch.object(listener, "_open_microphone"),
            patch.object(listener, "_read_audio_frames", frames),
            patch("agent_assistant.audio.recorder.sd.InputStream") as stream,
        ):
            for mode in (1, 2):
                for control, press in controls.items():
                    with self.subTest(mode=mode, control=control):
                        recording.clear()
                        self.view._show(control.startswith("overlay"))
                        self.view.qt.processEvents()
                        self.view.settings.mode.activated.emit(mode)
                        self.assertTrue(recording.wait(2))
                        self.view._poll()
                        self.assertTrue(chat.mic.isChecked())
                        self.assertEqual(self.view.last_state, State.RECORDING)
                        press()
                        stream.assert_not_called()
                        self.assertFalse(listener.active)
                        self.assertFalse(self.view.hold.active)
                        self.assertEqual(self.view.settings.mode.currentText(), "Manual")
                        self.assertFalse(self.view.chat.mic.isChecked())
                        listener.submit_recording.assert_not_called()

    def test_cancel_during_automatic_transcription_discards_late_words(self):
        from threading import Event

        started, finish = Event(), Event()

        def transcribe(audio, **kwargs):
            started.set()
            finish.wait(2)
            return "discard me"

        listener = self.app.wake_listener
        self.app.speech_recognizer = Mock()
        self.app.speech_recognizer.transcribe.side_effect = transcribe
        chat = self.view.chat
        for button, refresh in ((chat.mic, False), (chat.mic, True), (chat.action, True)):
            with self.subTest(control=button.toolTip(), refresh=refresh):
                started.clear()
                finish.clear()
                listener.thread = Mock()
                listener.thread.is_alive.return_value = True
                listener.stop_requested.clear()
                listener.recording_level = 0.1
                self.view._poll()
                job = self.app._submit_user_spoken_recording(np.ones(4800))
                listener.recording_level = None
                try:
                    self.assertTrue(started.wait(2))
                    if refresh:
                        self.view._poll()
                        self.assertEqual(self.view.last_state, State.TRANSCRIBING)
                    button.click()
                    self.assertFalse(listener.active)
                finally:
                    finish.set()
                job.result(2)
                self.view._poll()
                self.assertEqual(self.view.chat.history.toPlainText(), "")
                self.app.conversation.llm.chat.assert_not_called()
                self.assertFalse(self.app.conversation.history)

    def test_muting_after_transcription_keeps_the_reply_running(self):
        from threading import Event

        started, finish = Event(), Event()

        def answer(*args, **kwargs):
            started.set()
            finish.wait(2)
            return {"content": "My answer.", "tool_calls": []}

        listener = self.app.wake_listener
        listener.thread = Mock()
        listener.thread.is_alive.return_value = True
        self.app.speech_recognizer = Mock()
        self.app.speech_recognizer.transcribe.return_value = "My question"
        self.app.conversation.llm.chat.side_effect = answer
        job = self.app._submit_user_spoken_recording(np.ones(4800))
        try:
            self.assertTrue(started.wait(2))
            self.view._poll()
            self.assertEqual(self.view.last_state, State.THINKING)
            self.view.chat.mic.click()
            self.assertFalse(listener.active)
        finally:
            finish.set()
        job.result(2)
        self.view._poll()
        self.assertIn("My answer.", self.view.chat.history.toPlainText())
        self.assertEqual(len(self.app.conversation.history), 2)

    def test_stop_handles_queued_and_visible_voice_prompts(self):
        chat = self.view.chat
        for visible in (False, True):
            with self.subTest(visible=visible):
                self.app.current_turn = job = Future()
                with self.output.status(State.TRANSCRIBING):
                    self.view._poll()
                self.output.transcription("my question")
                with self.output.status(State.THINKING):
                    if visible:
                        self.view._poll()
                    chat.action.click()
                job.set_result(None)
                self.view._poll()
                self.assertEqual("my question" in chat.history.toPlainText(), visible)
                self.assertEqual("Voice request cancelled." in chat.history.toPlainText(), visible)
                self.assertFalse(chat.busy)

    def test_stop_preserves_a_queued_reply_with_its_question(self):
        self.app.current_turn = job = Future()
        self.view._poll()
        self.output.transcription("Question")
        self.output.begin_reply("Jarvis", False)
        self.output.write("Answer")
        self.view.chat.action.click()
        job.set_result(None)
        self.view._poll()
        history = self.view.chat.history.toPlainText()
        self.assertLess(history.index("Question"), history.index("Answer"))
        self.assertNotIn("cancelled", history)

    def test_close_chat_exits_instead_of_showing_overlay(self):
        from PySide6.QtCore import QTimer

        with patch("agent_assistant.interfaces.settings.input_devices", return_value={}):
            self.view.chat.settings_button.click()
        self.assertTrue(self.view.settings.isVisible())
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(self.view.qt.quit)
        timer.start(1000)
        QTimer.singleShot(0, self.view.chat.close)
        self.view.qt.exec()
        self.assertTrue(timer.isActive(), "Closing chat did not exit the Qt event loop")
        timer.stop()
        self.assertFalse(self.view.settings.isVisible())
        self.assertFalse(self.view.overlay.isVisible())

    def test_multiline_draft_grows_and_sends_only_on_enter(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        entry = self.view.chat.entry
        self.view.qt.processEvents()
        height = entry.height()
        entry.setPlainText("second")
        QTest.keyClick(entry, Qt.Key.Key_Home)
        QTest.keyClick(entry, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        QTest.keyClick(entry, Qt.Key.Key_Up)
        QTest.keyClicks(entry, "first")
        self.view.qt.processEvents()
        self.assertGreater(entry.height(), height)
        self.assertIsNone(self.app.current_turn)
        with patch.object(self.app, "submit_text") as submit:
            QTest.keyClick(entry, Qt.Key.Key_Return)
            submit.assert_called_once_with("first\nsecond")
        self.assertEqual(entry.toPlainText(), "")
        self.assertEqual(entry.height(), height)

    def test_context_warning_uses_draft_and_resets_with_history(self):
        chat = self.view.chat
        conversation = self.app.conversation
        conversation.history = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "A" * 6400},
        ]
        self.view._update_warning()
        self.assertTrue(chat.warning.isHidden())
        chat.entry.setPlainText("B" * 2000)
        self.view._update_warning()
        self.assertIn("older turns", chat.warning.text())
        self.assertFalse(chat.warning.isHidden())
        self.assertEqual(len(conversation.history), 2)
        chat.clear.click()
        self.assertTrue(chat.warning.isHidden())
        chat.entry.setPlainText("C" * 9000)
        self.view._update_warning()
        self.assertIn("full reply", chat.warning.text())

    def test_mic_picker_saves_device_and_recovers_from_invalid_input(self):
        devices = {3: "Default", 4: "Headset"}
        chat = self.view.chat
        with (
            patch("agent_assistant.interfaces.settings.input_devices", return_value=devices),
            patch("agent_assistant.application.input_devices", return_value=devices),
            patch("agent_assistant.application.sd.check_input_settings") as check,
        ):
            chat.settings_button.click()
            self.assertEqual(self.view.settings.device.currentData(), 3)
            self.view.settings.device.setCurrentIndex(1)
            self.view.settings.device.activated.emit(1)
            self.assertEqual(self.app.preferences.microphone_name, "Headset")
            self.assertEqual(self.app.audio_recorder.device, 4)
            check.side_effect = ValueError("Unsupported input")
            self.view.settings.device.setCurrentIndex(0)
            self.view.settings.device.activated.emit(0)
            self.assertEqual(self.view.settings.device.currentData(), 4)
            self.assertEqual(self.app.preferences.microphone, 4)
            self.assertFalse(self.app.wake_listener.active)

    def test_web_source_click_opens_only_valid_web_links(self):
        from PySide6.QtCore import Qt, QUrl
        from PySide6.QtTest import QTest

        url = "https://example.org/news?id=98"
        self.output.write_secondary_activity("- News — " + url, url=url)
        self.output.write(" Plain text")
        self.view._poll()
        self.view.qt.processEvents()
        history = self.view.chat.history
        cursor = history.document().find("New")
        self.assertEqual(cursor.charFormat().anchorHref(), url)
        self.assertFalse(history.document().find("Plain").charFormat().isAnchor())
        with patch("agent_assistant.interfaces.transcript.QDesktopServices.openUrl") as open_url:
            QTest.mouseClick(
                history.viewport(),
                Qt.MouseButton.LeftButton,
                pos=history.cursorRect(cursor).center(),
            )
            history.anchorClicked.emit(QUrl("file:///private.txt"))
            history.anchorClicked.emit(QUrl("javascript:alert(1)"))
            open_url.assert_called_once_with(QUrl(url))

    def test_global_shortcut_does_not_send_manual_or_cancelled_recordings(self):
        view = self.view
        with (
            patch("agent_assistant.audio.recorder.sd.InputStream") as stream,
            patch.object(self.app, "submit_voice") as submit,
        ):
            view.chat.mic.click()
            view._shortcut_event("press")
            view._shortcut_event("release")
            self.assertTrue(view.hold.active)
            view._stop()
            view._show(True)
            view._shortcut_event("press")
            stream.call_args.kwargs["callback"](np.ones((128, 1)), 128, None, None)
            view._cancel_shortcut()
            view._shortcut_event("release")
            submit.assert_not_called()
            self.assertFalse(view.hold.active)

            view._shortcut_event("press")
            view._shortcut_event("press")
            samples = np.ones((INPUT_HZ // 10, 1), dtype=np.float32)
            stream.call_args.kwargs["callback"](samples, len(samples), None, None)
            view._shortcut_event("release")
            view._shortcut_event("release")
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[0].size, SPEECH_HZ // 10)
            self.assertFalse(view.hold.active)
            self.assertTrue(view.overlay.mic_button.isEnabled())

    @patch("agent_assistant.interfaces.settings.input_devices", return_value={3: "Headset"})
    def test_settings_is_reusable_and_independent_of_chat(self, devices):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        chat, settings = self.view.chat, self.view.settings
        chat.entry.setPlainText("Keep my draft")
        self.view.qt.processEvents()
        size = chat.history.size()
        chat.settings_button.click()
        chat.settings_button.click()
        self.view.qt.processEvents()
        self.assertTrue(settings.isWindow())
        self.assertTrue(settings.isVisible())
        self.assertFalse(settings.isModal())
        self.assertEqual(chat.history.size(), size)
        devices.assert_called_once()
        QTest.keyClick(settings, Qt.Key.Key_Escape)
        self.assertFalse(settings.isVisible())
        self.assertTrue(chat.isVisible())
        self.assertEqual(chat.entry.toPlainText(), "Keep my draft")
        chat.settings_button.click()
        self.assertEqual(devices.call_count, 2)
        chat.overlay.click()
        self.assertFalse(settings.isVisible())
        self.assertTrue(self.view.overlay.isVisible())

    def test_volume_previews_while_dragging_and_saves_on_release(self):
        settings = self.view.settings
        self.assertEqual(settings.volume.value(), 100)
        playback = self.app.speech_synthesizer.playback
        self.app.current_turn = Future()
        self.view._poll()
        self.assertTrue(settings.volume.isEnabled())
        with patch.object(self.app, "remember", wraps=self.app.remember) as remember:
            settings.volume.setSliderDown(True)
            settings.volume.setValue(75)
            settings.volume.setValue(38)
            self.assertEqual(settings.percent.text(), "38%")
            self.assertEqual(playback.volume, 38)
            remember.assert_not_called()
            settings.volume.setSliderDown(False)
            remember.assert_called_once_with(volume=38)
        self.assertEqual(self.app.preferences.volume, 38)
        settings.volume.setValue(0)
        self.assertEqual(self.app.preferences.volume, 0)
        self.assertEqual(playback.gain, 0)
        self.app.current_turn.set_result(None)

    @patch("agent_assistant.interfaces.settings.input_devices", return_value={3: "Headset"})
    def test_voice_controls_apply_and_reset_without_changing_volume(self, devices):
        from agent_assistant.audio.config import VoiceDetectionData

        settings = self.view.settings
        self.view.chat.settings_button.click()
        controls = settings.detection
        self.assertFalse(controls.isVisible())
        settings.advanced.click()
        self.view.qt.processEvents()
        self.assertTrue(controls.isVisible())
        settings.volume.setValue(32)
        controls.speech.setValue(75)
        controls.wake.setValue(0)
        controls.silence.setValue(controls.silence.minimum())
        controls.wait.setValue(controls.wait.maximum())
        expected = VoiceDetectionData(75, 0, 400, 10000)
        self.assertEqual(self.app.preferences.detection, expected)
        self.assertEqual(self.app.wake_listener.detection_data, expected)
        with patch.object(self.app, "remember", wraps=self.app.remember) as remember:
            controls.reset.click()
            remember.assert_called_once_with(detection=None)
        self.assertEqual(self.app.wake_listener.detection_data, VoiceDetectionData())
        self.assertEqual(controls.speech.value(), 50)
        self.assertEqual(controls.wake.value(), 50)
        self.assertIsNone(self.app.preferences.detection)
        self.assertEqual(self.app.preferences.volume, 32)
        settings.advanced.click()
        self.assertFalse(controls.isVisible())
