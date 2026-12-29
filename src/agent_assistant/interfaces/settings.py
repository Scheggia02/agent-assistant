"""Non-modal desktop settings. Changes apply to the shared session immediately."""

import sys

import sounddevice as sd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.application import Application
from agent_assistant.audio.recorder import input_devices
from agent_assistant.config import PERSONAS

MODE_LABELS = ("Manual", "Wake word", "Live")


def _section(column: QVBoxLayout, title: str) -> QVBoxLayout:
    heading = QLabel(title)
    heading.setObjectName("section")
    column.addWidget(heading)
    panel = QFrame()
    panel.setObjectName("settings")
    column.addWidget(panel)
    controls = QVBoxLayout(panel)
    controls.setContentsMargins(16, 14, 16, 14)
    controls.setSpacing(12)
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


class SettingsDialog(QDialog):
    """Keep the pickers and saved speech controls independent of the chat layout."""

    def __init__(self, parent: QWidget, app: Application) -> None:
        super().__init__(parent)
        self.app = app
        self.setWindowTitle("Settings")
        self.setMinimumWidth(450)
        column = QVBoxLayout(self)
        column.setContentsMargins(22, 18, 22, 22)
        column.setSpacing(10)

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

    def present(self) -> None:
        """Reuse the same dialog and refresh the device list on each opening."""
        if not self.isVisible():
            self._load_devices()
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
        self.model.setEnabled(not busy)
        self.persona.setEnabled(not busy)
        self.device.setEnabled(not busy)
        self.thinking.setEnabled(not busy and bool(self.app.conversation.llm.supports_thinking))
        self.mode.setEnabled(not recording and not switching)
        self.mode.setCurrentIndex(mode)
        self.speech.setEnabled(not switching)
        self.speech.setChecked(self.app.tts_enabled)
        self.volume.setEnabled(not switching)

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
