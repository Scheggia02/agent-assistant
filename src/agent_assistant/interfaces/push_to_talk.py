"""One manual stream shared by the two desktop views."""

import sounddevice as sd

from agent_assistant.application import Application
from agent_assistant.audio.recorder import Recording


class HoldToTalk:
    """Pause hands-free input while the manual button owns the microphone."""

    def __init__(self, app: Application) -> None:
        self.app = app
        self.recording = Recording(app.audio_recorder)
        self._resume = False

    @property
    def active(self) -> bool:
        return self.recording.stream is not None

    def press(self) -> None:
        if self.active:
            return

        self._resume = self.app.wake_listener.active
        self.app.mute()
        self.app.interrupt()
        try:
            self.app.prepare_microphone()
            self.recording.start()
        except (sd.PortAudioError, OSError, ValueError) as error:
            self.app.output.error(f"Microphone unavailable. {error}")
            self._restore()

    def release(self, *, send: bool, closing: bool = False) -> None:
        if not self.active:
            return

        try:
            audio = self.recording.finish(send=send)
            if audio is not None:
                self.app.submit_voice(audio)
            elif send:
                self.app.output.error("No audio recorded.")
        except (sd.PortAudioError, OSError, ValueError) as error:
            self.app.output.error(f"Recording failed. {error}")
        finally:
            if not closing:
                self._restore()

    def _restore(self) -> None:
        if self._resume:
            self.app.wake_listener.start()

        self._resume = False
