"""Non-modal desktop settings. Changes apply to the shared session immediately."""

import sys

import sounddevice as sd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.application import Application
from agent_assistant.audio.config import (
    FRAME_MS,
    SILENCE_RANGE_MS,
    WAIT_RANGE_MS,
    VoiceDetectionData,
)
from agent_assistant.audio.recorder import input_devices
from agent_assistant.config import PERSONAS
from agent_assistant.interfaces.voice_lab import VoiceLab

MODE_LABELS = ("Manual", "Wake word", "Live")


def _section(column: QVBoxLayout, title: str) -> QVBoxLayout:
    heading = QLabel(title)
    heading.setObjectName("section")
    column.addWidget(heading)
    panel = QFrame()
    panel.setObjectName("settings")
    column.addWidget(panel)
    controls = QVBoxLayout(panel)
    controls.setContentsMargins(16, 12, 16, 12)
    controls.setSpacing(10)
    return controls


def _picker(column: QVBoxLayout, name: str) -> QComboBox:
    row = QHBoxLayout()
    label = QLabel(name)
    label.setMinimumWidth(96)
    picker = QComboBox()
    picker.setAccessibleName(name)
    picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    label.setBuddy(picker)
    row.addWidget(label)
    row.addWidget(picker, 1)
    column.addLayout(row)
    return picker


class _DetectionControls(QWidget):
    """Edit a single hands-free profile shared by Wake and Live."""

    def __init__(self, app: Application) -> None:
        super().__init__()
        self.app = app
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.speech = self._slider(
            grid, "Speech sensitivity", "Detect quieter speech in Wake and Live."
        )
        self.wake = self._slider(
            grid, "Wake word sensitivity", "Recognize the wake phrase more easily."
        )
        self.silence = self._slider(
            grid,
            "Silence before sending",
            "Pause after speaking in Wake or Live.",
            SILENCE_RANGE_MS,
        )
        self.wait = self._slider(
            grid, "Wait for speech", "Time to start speaking after the wake tone.", WAIT_RANGE_MS
        )
        self.reset = QPushButton("Reset to defaults")
        self.reset.setAutoDefault(False)
        self.reset.setToolTip("Reset only these four voice settings")
        grid.addWidget(self.reset, grid.rowCount(), 0, 1, 3, Qt.AlignmentFlag.AlignRight)
        self._resetting = False
        self._set_values(app.wake_listener.detection_data)
        self.reset.clicked.connect(self._reset)
        for slider in (self.speech, self.wake, self.silence, self.wait):
            slider.valueChanged.connect(self._apply)

    def _slider(
        self, grid: QGridLayout, name: str, hint: str, durations: tuple[int, int] | None = None
    ) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(name)
        slider.setToolTip(hint)
        slider.setTracking(False)
        if durations:
            slider.setRange(durations[0] // FRAME_MS, durations[1] // FRAME_MS)
        else:
            slider.setRange(0, 100)
        label = QLabel(name)
        label.setBuddy(slider)
        label.setToolTip(hint)
        value = QLabel()
        value.setMinimumWidth(value.fontMetrics().horizontalAdvance("10.00 s"))
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def display(position: int) -> None:
            value.setText(f"{position * FRAME_MS / 1000:.2f} s" if durations else f"{position}%")

        slider.sliderMoved.connect(display)
        slider.valueChanged.connect(display)
        display(slider.value())
        row = grid.rowCount()
        grid.addWidget(label, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(value, row, 2)
        return slider

    def _set_values(self, detection: VoiceDetectionData) -> None:
        self.speech.setValue(detection.speech_sensitivity)
        self.wake.setValue(detection.wake_sensitivity)
        self.silence.setValue(detection.silence_ms // FRAME_MS)
        self.wait.setValue(detection.wait_ms // FRAME_MS)

    def _reset(self) -> None:
        # Keep the readouts in sync while committing the four changes together.
        self._resetting = True
        self._set_values(VoiceDetectionData())
        self._resetting = False
        self._apply()

    def _apply(self) -> None:
        if self._resetting:
            return
        detection = VoiceDetectionData(
            speech_sensitivity=self.speech.value(),
            wake_sensitivity=self.wake.value(),
            silence_ms=self.silence.value() * FRAME_MS,
            wait_ms=self.wait.value() * FRAME_MS,
        )
        self.app.wake_listener.detection_data = detection
        self.app.remember(detection=None if detection == VoiceDetectionData() else detection)


class SettingsDialog(QDialog):
    """Keep the pickers and saved speech controls independent of the chat layout."""

    def __init__(self, parent: QWidget, app: Application) -> None:
        super().__init__(parent)
        self.app = app
        self.setWindowTitle("Settings")
        self.setMinimumWidth(470)
        self.resize(470, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)
        self.contents = QWidget()
        scroll.setWidget(self.contents)
        column = QVBoxLayout(self.contents)
        column.setAlignment(Qt.AlignmentFlag.AlignTop)
        column.setContentsMargins(22, 18, 22, 22)
        column.setSpacing(8)

        assistant = _section(column, "Assistant")
        self.persona = _picker(assistant, "Persona")
        for key, profile in PERSONAS.items():
            self.persona.addItem(profile.name, key)
        self.model = _picker(assistant, "Model")
        self.model.setPlaceholderText("Choose a model")
        self.model.addItems(app.models)
        self.thinking = QCheckBox("Thinking")
        self.thinking.clicked.connect(self._thinking)
        assistant.addWidget(self.thinking)

        column.addSpacing(4)
        inputs = _section(column, "Voice input")
        self.device = _picker(inputs, "Microphone")
        self.device.activated.connect(self._select_device)
        self.mode = _picker(inputs, "Mode")
        self.mode.addItems(MODE_LABELS)
        self.mode.setToolTip("Manual uses the mic button. Live sends after a pause.")
        self.shortcut = QCheckBox("Global push-to-talk")
        self.shortcut.setToolTip("Ask the desktop to assign a hold-to-talk shortcut")
        inputs.addWidget(self.shortcut)
        if sys.platform != "linux":
            self.shortcut.hide()

        self.advanced = QToolButton()
        self.advanced.setText("Advanced voice settings")
        self.advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced.setCheckable(True)
        self.advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced.setCursor(Qt.CursorShape.PointingHandCursor)
        inputs.addWidget(self.advanced)
        self.detection = _DetectionControls(app)
        self.detection.hide()
        inputs.addWidget(self.detection)
        self.advanced.toggled.connect(self._toggle_advanced)

        column.addSpacing(4)
        speech = _section(column, "Voice output")
        self.speech = QCheckBox("Speak replies")
        self.speech.clicked.connect(self._speech)
        speech.addWidget(self.speech)
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setAccessibleName("Reply volume")
        self.volume.setRange(0, 100)
        self.volume.setValue(app.speech_synthesizer.playback.volume)
        self.percent = QLabel(f"{self.volume.value()}%")
        self.percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.percent.setMinimumWidth(self.percent.fontMetrics().horizontalAdvance("100%"))
        row = QHBoxLayout()
        label = QLabel("Volume")
        label.setBuddy(self.volume)
        label.setMinimumWidth(96)
        row.addWidget(label)
        row.addWidget(self.volume, 1)
        row.addWidget(self.percent)
        speech.addLayout(row)
        self.volume.valueChanged.connect(self._volume_changed)
        self.volume.sliderReleased.connect(self._save_volume)

        self.voice_lab = QPushButton("Open voice lab")
        self.voice_lab.setAutoDefault(False)
        self.voice_lab.clicked.connect(self._open_voice_lab)
        speech.addWidget(self.voice_lab)

    def _open_voice_lab(self) -> None:
        listener = self.app.wake_listener
        if self.app.turn_pending() or listener.recording_level is not None:
            return

        # Don't feed the audition back into Live or Wake.
        resume = listener.active
        if resume:
            listener.mute()
        try:
            dialog = VoiceLab(self, self.app)
            dialog.exec()
            dialog.deleteLater()
        finally:
            if resume:
                listener.start()

    def _toggle_advanced(self, expanded: bool) -> None:
        self.advanced.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.detection.setVisible(expanded)
        # Let Qt recompute the layout before shrinking the dialog.
        QTimer.singleShot(0, self._fit_height)

    def _fit_height(self) -> None:
        height = min(
            self.contents.sizeHint().height(), self.screen().availableGeometry().height() - 80
        )
        self.resize(self.width(), height)

    def present(self) -> None:
        """Reuse the same dialog and refresh the device list on each opening."""
        if not self.isVisible():
            self._load_devices()
            self._fit_height()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _volume_changed(self, percent: int) -> None:
        self.percent.setText(f"{percent}%")
        self.app.speech_synthesizer.playback.volume = percent
        if not self.volume.isSliderDown():
            self._save_volume()

    def _save_volume(self) -> None:
        # A drag previews each step but only writes preferences on release.
        if self.volume.value() != self.app.preferences.volume:
            self.app.remember(volume=self.volume.value())

    def _thinking(self, checked: bool) -> None:
        self.app.conversation.llm.set_thinking_enabled(checked)
        self.app.remember(thinking=checked)

    def _speech(self, checked: bool) -> None:
        self.app.tts_enabled = checked
        self.app.remember(tts_enabled=checked)

    def sync_selection(self) -> None:
        """Restore the actual model and persona after a successful or failed switch."""
        llm = self.app.conversation.llm
        self.thinking.setChecked(llm.thinking_enabled)
        self.thinking.setToolTip(
            "Enable thinking for replies" if llm.supports_thinking else "Unavailable for this model"
        )
        if llm.model and self.model.findText(llm.model) < 0:
            self.model.addItem(llm.model)
        self.model.setCurrentIndex(self.model.findText(llm.model))
        self.model.setToolTip(llm.model)
        self.persona.setCurrentIndex(self.persona.findData(self.app.persona))

    def sync_activity(self, *, busy: bool, switching: bool, recording: bool, mode: int) -> None:
        """Keep shared controls in sync with changes from the overlay and voice workers."""
        self.voice_lab.setEnabled(not busy)
        self.model.setEnabled(not busy)
        self.persona.setEnabled(not busy)
        self.device.setEnabled(not busy)
        self.thinking.setEnabled(not busy and bool(self.app.conversation.llm.supports_thinking))
        self.mode.setEnabled(not recording and not switching)
        self.mode.setCurrentIndex(mode)
        self.speech.setEnabled(not switching)
        self.speech.setChecked(self.app.tts_enabled)
        self.volume.setEnabled(not switching)
        self.detection.setEnabled(not switching)

    def _load_devices(self) -> None:
        """Refresh only when opening Settings. Listing inputs does not start capture."""
        picker = self.device
        picker.clear()
        picker.setToolTip("")
        try:
            devices = input_devices()
            if not devices:
                picker.setPlaceholderText("No inputs found")
                return

            self.app.prepare_microphone(devices)
            for device, name in devices.items():
                picker.addItem(f"{device} · {name}", device)
            picker.setCurrentIndex(picker.findData(self.app.audio_recorder.device))
            picker.setPlaceholderText("Choose an input")
            picker.setToolTip(picker.currentText())
        except (OSError, ValueError, sd.PortAudioError) as error:
            self.app.output.error(f"Cannot list microphones. {error}")

    def _select_device(self, index: int) -> None:
        picker = self.device
        try:
            self.app.microphone(str(picker.itemData(index)))
        except (OSError, ValueError, sd.PortAudioError) as error:
            picker.setCurrentIndex(picker.findData(self.app.audio_recorder.device))
            self.app.output.error(f"Microphone unavailable. {error}")
        picker.setToolTip(picker.currentText())
