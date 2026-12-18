import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import SimpleQueue
from threading import Event

from agent_assistant.conversation import Conversation
from agent_assistant.reply_playback import ReplyPlayback
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.terminal import stream_reply

# Wait for whitespace so decimal points and partial tokens stay intact.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


class ReplyInterrupted(Exception):
    """Stop the stream before Conversation commits an incomplete answer."""


def spoken_reply(
    conversation: Conversation,
    question: str,
    speaker: SpeechSynthesizer,
    stop: Event | None = None,
    *,
    audio_stop: Event | None = None,
    worker: ThreadPoolExecutor | None = None,
    background: bool = False,
) -> str:
    """Stream text and optionally leave playback on the session's speech worker."""
    stop = stop or Event()
    audio_stop = audio_stop or stop
    sentences = SimpleQueue()
    pending = ""

    def synthesize():
        output = ReplyPlayback(speaker.playback, audio_stop)
        try:
            while (sentence := sentences.get()) is not None:
                if not output.ready():
                    break
                if speaker.engine == "pocket":
                    for audio in speaker.pocket_parts(sentence):
                        output.enqueue(*audio)
                        if not output.ready():
                            return
                    continue
                audio = speaker.render(sentence)
                if audio is not None:
                    output.enqueue(*audio)
        finally:
            output.close()

    def receive(text: str):
        nonlocal pending
        if stop.is_set():
            raise ReplyInterrupted
        if audio_stop.is_set():
            return
        *complete, pending = _BOUNDARY.split(pending + text)
        for sentence in complete:
            if sentence.strip():
                sentences.put(sentence.strip())

    def report_error(speech):
        if error := speech.exception():
            print(f"Could not speak the reply: {error}")

    pool_context = nullcontext(worker) if worker else ThreadPoolExecutor(max_workers=1)
    with pool_context as pool:
        speech = pool.submit(synthesize)
        try:
            answer = stream_reply(conversation, question, on_text=receive)
            if stop.is_set():
                audio_stop.set()
                return ""
            if not audio_stop.is_set() and pending.strip():
                sentences.put(pending.strip())
        except ReplyInterrupted:
            audio_stop.set()
            return ""
        except BaseException:
            audio_stop.set()
            raise
        finally:
            sentences.put(None)

        if background:
            speech.add_done_callback(report_error)
        else:
            report_error(speech)
        return answer
