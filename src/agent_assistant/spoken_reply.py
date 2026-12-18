import re
from concurrent.futures import ThreadPoolExecutor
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
) -> str:
    """Stream text, render sentences in order and play them concurrently."""
    stop = stop or Event()
    sentences = SimpleQueue()
    pending = ""

    def synthesize():
        output = ReplyPlayback(speaker.playback, stop)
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
        *complete, pending = _BOUNDARY.split(pending + text)
        for sentence in complete:
            if sentence.strip():
                sentences.put(sentence.strip())

    with ThreadPoolExecutor(max_workers=1) as worker:
        speech = worker.submit(synthesize)
        try:
            answer = stream_reply(conversation, question, on_text=receive)
            if stop.is_set():
                return ""
            if pending.strip():
                sentences.put(pending.strip())
        except ReplyInterrupted:
            return ""
        except BaseException:
            stop.set()
            raise
        finally:
            sentences.put(None)

        if error := speech.exception():
            print(f"Could not speak the reply: {error}")
            import traceback
            traceback.print_exception(
                    type(error),
                    error,
                    error.__traceback__,
                )
        return answer
