"""One reply per turn, with optional speech on the application's worker."""

from __future__ import annotations

import re
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Event

from agent_assistant.audio.playback import ReplyPlayback
from agent_assistant.interfaces.output import AssistantState, OutputInterface
from agent_assistant.interfaces.terminal import Terminal
from agent_assistant.llm import ReplyInterrupted, check_cancelled
from agent_assistant.llm.conversation import Conversation
from agent_assistant.speech.synthesizer import SpeechSynthesizer

# Wait for whitespace so decimal points and partial tokens stay intact.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(kw_only=True)
class Reply:
    """Stream one cancellable turn with optional speech."""

    conversation: Conversation
    question: str
    typed: bool = False
    assistant_name: str = "Assistant"
    stop: Event | None = None
    background_audio: bool = False
    speech: SpeechStream | None = None
    output: OutputInterface = field(default_factory=Terminal)
    _started: bool = field(default=False, init=False)

    def run(self) -> str:
        if self.stop and self.stop.is_set():
            return ""

        # CLI text turns release the prompt while playback continues.
        playback = (
            self.speech.play(background=self.background_audio) if self.speech else nullcontext()
        )

        try:
            with playback, self.output.status(AssistantState.THINKING):
                answer = self.conversation.ask(
                    self.question, on_text=self.receive, stop=self.stop, typed=self.typed
                )
                if not self._started:
                    self.receive(answer)  # Some backends only return a final answer.

                self.output.separator()
                return answer

        except ReplyInterrupted:
            return ""

    def receive(self, text: str) -> None:
        check_cancelled(self.stop)

        if self.speech:
            self.speech.write(text)

        if not self._started:
            text = text.lstrip()
            if not text:
                return

            self.output.begin_reply(self.assistant_name, self.conversation.llm.thinking_enabled)
            self._started = True

        self.output.write(text)


@dataclass
class SpeechStream:
    """Queue complete sentences while the model continues generating text."""

    speaker: SpeechSynthesizer
    worker: ThreadPoolExecutor
    stop: Event = field(default_factory=Event)
    output: OutputInterface = field(default_factory=Terminal)
    _sentences: SimpleQueue[str | None] = field(default_factory=SimpleQueue, init=False)
    _pending: str = field(default="", init=False)

    def write(self, text: str) -> None:
        if self.stop.is_set():
            return

        *complete, self._pending = _BOUNDARY.split(self._pending + text)
        for sentence in complete:
            if sentence.strip():
                self._sentences.put(sentence.strip())

    @contextmanager
    def play(self, *, background: bool) -> Generator[None]:
        task = self.worker.submit(self._synthesize)
        try:
            yield
            if not self.stop.is_set() and self._pending.strip():
                self._sentences.put(self._pending.strip())
        except BaseException:
            self.stop.set()
            raise
        finally:
            self._sentences.put(None)
            if background or self.stop.is_set():
                task.add_done_callback(self._report_error)
            else:
                self._report_error(task)

    def _report_error(self, task: Future) -> None:
        if error := task.exception():
            self.output.error(f"Could not speak the reply: {error}")

    def _synthesize(self) -> None:
        output = ReplyPlayback(self.speaker.playback, self.stop)
        try:
            while (sentence := self._sentences.get()) is not None:
                if not output.ready():
                    return

                for audio in self._render(sentence):
                    output.enqueue(*audio)
                    if not output.ready():
                        return
        finally:
            output.close()

    def _render(self, sentence: str):
        if self.speaker.engine == "pocket":
            yield from self.speaker.pocket_parts(sentence)

        elif (audio := self.speaker.render(sentence)) is not None:
            yield audio
