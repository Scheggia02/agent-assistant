import re
from concurrent.futures import ThreadPoolExecutor

from agent_assistant.conversation import Conversation
from agent_assistant.speech_synthesizer import SpeechSynthesizer

# Wait for whitespace so decimal points and partial tokens stay intact.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")

def spoken_reply(
    conversation: Conversation, question: str, speaker: SpeechSynthesizer
) -> str:
    """Consume Ollama tokens while a single worker plays sentences in order."""
    pending = ""
    with ThreadPoolExecutor(max_workers=1) as player:
        jobs = []

        def receive(text: str):
            nonlocal pending
            *sentences, pending = _BOUNDARY.split(pending + text)
            for sentence in sentences:
                if sentence.strip():
                    jobs.append(player.submit(speaker.speak, sentence.strip()))

        try:
            answer = conversation.ask(question, on_text=receive)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise

        if pending.strip():
            jobs.append(player.submit(speaker.speak, pending.strip()))
        print(f"\nAssistant: {answer}\n")

        for job in jobs:
            if error := job.exception():
                print(f"Could not speak the reply: {error}")
                break
        return answer
