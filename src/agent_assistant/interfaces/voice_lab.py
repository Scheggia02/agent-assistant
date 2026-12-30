"""Audition local voices without sending a conversation turn."""

from concurrent.futures import Future
from copy import copy
from threading import Event

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from agent_assistant.application import Application
from agent_assistant.config import PERSONAS
from agent_assistant.speech.effects import EFFECTS
from agent_assistant.speech.voices import VoiceSettings, installed_voices


def _voice_label(name: str) -> str:
    accent = {"af": "US", "am": "US", "bf": "UK", "bm": "UK"}
    prefix, _, voice = name.partition("_")
    if prefix in accent:
        return f"{voice.title()} · {accent[prefix]}"
    return name.replace("_", " ").title()


class VoiceLab(QDialog):
    """Edit a draft for the selected persona. Only Save changes the live voice."""

    def __init__(self, parent: QWidget, app: Application) -> None:
        super().__init__(parent)
        self.app = app
        self.defaults = VoiceSettings.from_profile(PERSONAS[app.persona])
        self.installed = installed_voices()
        # Share the loaded model and playback volume, but keep draft selections separate.
        self.speaker = copy(app.speech_synthesizer)
        self.preview_stop = Event()
        self.voice_task: Future[None] | None = None
        self.saving = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._check_task_completion)
        self.setWindowTitle(f"Voice lab · {PERSONAS[app.persona].name}")
        self.setMinimumWidth(465)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        self.controls = QWidget()
        grid = QGridLayout(self.controls)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)
        grid.setColumnStretch(1, 1)
        layout.addWidget(self.controls)

        if app.persona == "aegis":
            choices = QHBoxLayout()
            for title, weights in (
                ("Onyx + Fenrir", self.defaults.weights),
                ("Onyx solo", {"am_onyx": 100}),
                ("Echo + Adam", {"am_echo": 60, "am_adam": 40}),
            ):
                button = QPushButton(title)
                button.setAutoDefault(False)
                button.clicked.connect(lambda checked=False, w=weights: self._set_mix("kokoro", w))
                choices.addWidget(button)
            grid.addLayout(choices, 0, 0, 1, 3)

        self.engine = QComboBox()
        for engine in self.installed:
            self.engine.addItem(engine.title(), engine)
        self.engine.currentIndexChanged.connect(self._populate)
        grid.addWidget(QLabel("Engine"), 1, 0)
        grid.addWidget(self.engine, 1, 1, 1, 2)
        self.voices = []
        self.weights = []
        for i in range(3):
            picker = QComboBox()
            picker.setAccessibleName(f"Voice {i + 1}")
            weight = QSpinBox()
            weight.setAccessibleName(f"Weight {i + 1}")
            weight.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
            weight.setRange(1, 100)
            weight.setValue(50)
            picker.currentIndexChanged.connect(lambda: self._update_mix())
            weight.valueChanged.connect(self._update_mix)
            self.voices.append(picker)
            self.weights.append(weight)
            grid.addWidget(QLabel("Voice" if not i else f"Blend {i}"), 2 + i, 0)
            grid.addWidget(picker, 2 + i, 1)
            grid.addWidget(weight, 2 + i, 2)
        self.mix = QLabel()
        grid.addWidget(self.mix, 5, 0, 1, 3)

        self.speed = self._slider(grid, 6, "Speed", 50, 200)
        self.effect = QComboBox()
        for key, name in EFFECTS.items():
            self.effect.addItem(name, key)
        grid.addWidget(QLabel("Effect"), 7, 0)
        grid.addWidget(self.effect, 7, 1, 1, 2)
        self.intensity = self._slider(grid, 8, "Intensity", 0, 100)
        self.effect.currentIndexChanged.connect(
            lambda: self.intensity.setEnabled(self.effect.currentData() != "A")
        )
        self.line = QLineEdit("We have ten minutes. Let's make them count.")
        self.line.setAccessibleName("Preview text")
        self.line.setMaxLength(200)
        grid.addWidget(QLabel("Sample"), 9, 0)
        grid.addWidget(self.line, 9, 1, 1, 2)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.reset = QPushButton("Reset")
        self.preview = QPushButton("Preview")
        self.save = QPushButton("Save")
        self.save.setProperty("role", "primary")
        cancel = QPushButton("Cancel")
        for button in (self.reset, self.preview, cancel, self.save):
            button.setAutoDefault(False)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.reset.clicked.connect(lambda: self._load_settings(self.defaults))
        cancel.clicked.connect(self.reject)
        self.preview.clicked.connect(self._toggle_preview)
        self.line.returnPressed.connect(self._toggle_preview)
        self.save.clicked.connect(lambda: self._start_voice_task(saving=True))
        self._load_settings((app.preferences.voices or {}).get(app.persona, self.defaults))

    def _slider(self, grid: QGridLayout, row: int, title: str, low: int, high: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setAccessibleName(title)
        value = QLabel()

        def display(n: int) -> None:
            value.setText(f"{n / 100:.2f}×" if title == "Speed" else f"{n}%")

        slider.valueChanged.connect(display)
        display(slider.value())
        grid.addWidget(QLabel(title), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(value, row, 2)
        return slider

    def _load_settings(self, settings: VoiceSettings) -> None:
        self._set_mix(settings.engine, settings.weights)
        self.speed.setValue(round(settings.speed * 100))
        self.effect.setCurrentIndex(self.effect.findData(settings.effect))
        self.intensity.setValue(settings.intensity)
        self.intensity.setEnabled(settings.effect != "A")
        self.status.setText("Preview uses reply volume. Save changes this voice only.")

    def _populate(self) -> None:
        engine = self.engine.currentData()
        for i, picker in enumerate(self.voices):
            picker.clear()
            if i:
                picker.addItem("None", "")
            picker.setEnabled(not i or engine == "kokoro")
            for name in self.installed[engine]:
                picker.addItem(_voice_label(name), name)
        self._update_mix()

    def _set_mix(self, engine: str, weights: dict[str, int]) -> None:
        if self.engine.currentData() == engine:
            self._populate()
        else:
            self.engine.setCurrentIndex(self.engine.findData(engine))
        for i, (name, weight) in enumerate(weights.items()):
            picker = self.voices[i]
            if picker.findData(name) < 0:
                picker.addItem(f"{_voice_label(name)} (missing)", name)
            picker.setCurrentIndex(picker.findData(name))
            self.weights[i].setValue(weight)

    def _update_mix(self) -> None:
        values = []
        for picker, weight in zip(self.voices, self.weights, strict=True):
            active = bool(picker.currentData())
            weight.setEnabled(active and self.engine.currentData() == "kokoro")
            if active:
                values.append(weight.value())
        shares = " / ".join(f"{n / sum(values):.0%}" for n in values)
        self.mix.setText(f"Relative weights   ·   {shares}" if shares else "No voices installed")

    def _read_settings(self) -> VoiceSettings:
        engine = self.engine.currentData()
        weights = {}
        for picker, weight in zip(self.voices, self.weights, strict=True):
            name = picker.currentData()
            if not name:
                continue
            if name not in self.installed[engine]:
                raise ValueError(f"Install the {name} voice or select another voice.")
            if name in weights:
                raise ValueError("Choose different voices for the blend.")
            weights[name] = weight.value()
        return VoiceSettings(
            engine,
            weights,
            self.speed.value() / 100,
            self.effect.currentData(),
            self.intensity.value(),
        )

    def _toggle_preview(self) -> None:
        if self.voice_task:
            self.preview_stop.set()
            self.status.setText("Stopping…")
        else:
            self._start_voice_task(saving=False)

    def _start_voice_task(self, *, saving: bool) -> None:
        try:
            settings = self._read_settings()
        except ValueError as error:
            self.status.setText(str(error))
            return
        text = self.line.text().strip()
        if not saving and not text:
            self.status.setText("Enter a line to preview.")
            return
        self.saving = saving
        self.preview_stop.clear()
        if saving:
            self.voice_task = self.app.save_voice(settings)
            self.status.setText("Saving…")
        else:
            self.voice_task = self._queue_preview(settings, text)
            self.preview.setText("Stop")
            self.status.setText("Preparing and playing the sample…")
        self.controls.setEnabled(False)
        self.preview.setEnabled(not saving)
        self.reset.setEnabled(False)
        self.save.setEnabled(False)
        self.timer.start(40)

    def _queue_preview(self, settings: VoiceSettings, text: str) -> Future[None]:
        # Capture the draft on the UI thread. The speech worker must not read
        # widgets or change the persona's active voice.
        profile = settings.apply(PERSONAS[self.app.persona])
        speaker = self.speaker
        stop = self.preview_stop

        def play_sample() -> None:
            speaker.select_voice(profile)
            speaker.speak(text, stop=stop)

        return self.app.submit_speech_task(play_sample)

    def _check_task_completion(self) -> None:
        if not self.voice_task or not self.voice_task.done():
            return
        self.timer.stop()
        error = self.voice_task.exception()
        self.voice_task = None
        if self.saving and not error:
            self.accept()
            return
        self.saving = False
        self.controls.setEnabled(True)
        self.preview.setText("Preview")
        self.preview.setEnabled(True)
        self.reset.setEnabled(True)
        self.save.setEnabled(True)
        self.status.setText(str(error) if error else "Ready")

    def reject(self) -> None:
        """Stop an audition before handing the microphone back to the listener."""
        if self.saving:
            return
        self.preview_stop.set()
        super().reject()
