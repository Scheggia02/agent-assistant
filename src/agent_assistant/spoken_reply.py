import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from agent_assistant.conversation import Conversation
from agent_assistant.speech_synthesizer import SpeechSynthesizer

# Wait for whitespace so decimal points and partial tokens stay intact.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


class ReplyInterrupted(Exception):
    """Stop the stream before Conversation commits an incomplete answer."""


def spoken_reply(
    conversation: Conversation, question: str, speaker: SpeechSynthesizer,
    stop: Event | None = None,
) -> str:
    """Consume Ollama tokens while a single worker plays sentences in order."""
    pending = ""
    with ThreadPoolExecutor(max_workers=1) as player:
        jobs = []

        def play(sentence):
            if stop is None:
                speaker.speak(sentence)
            elif not stop.is_set():
                speaker.speak(sentence, stop=stop)

        def receive(text: str):
            nonlocal pending
            if stop is not None and stop.is_set():
                raise ReplyInterrupted
            *sentences, pending = _BOUNDARY.split(pending + text)
            for sentence in sentences:
                if sentence.strip():
                    jobs.append(player.submit(play, sentence.strip()))

        try:
            answer = conversation.ask(question, on_text=receive)
        except ReplyInterrupted:
            return ""
        except BaseException:
            for job in jobs:
                job.cancel()
            raise

        if stop is not None and stop.is_set():
            return ""
        if pending.strip():
            jobs.append(player.submit(play, pending.strip()))
        print(f"\nAssistant: {answer}\n")

        for job in jobs:
            if error := job.exception():
                print(f"Could not speak the reply: {error}")
                break
        return answer
