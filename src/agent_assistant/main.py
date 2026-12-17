import os
import signal
from threading import Lock

from httpx import HTTPError
from ollama import RequestError, ResponseError

from agent_assistant.audio import AudioRecorder
from agent_assistant.config import OLLAMA_HOST, OLLAMA_MODEL, SYSTEM_PROMPT
from agent_assistant.conversation import Conversation
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.speech_recognizer import SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.spoken_reply import spoken_reply
from agent_assistant.wake import WakeListener


def is_quit_input(text: str) -> bool:
    return text.lower() in {"/quit", "/q", "/exit"}


def is_reset_input(text: str) -> bool:
    return text.lower() in {"/reset", "/r"}


def is_voice_input(text: str) -> bool:
    return text.lower() in {"/voice", "/v"}


def _terminate(signum, frame):
    # Unwind the CLI even when blocked in input() on terminal closure.
    raise SystemExit(128 + signum)


def main():
    print("Starting local robot assistant...")

    llm = OllamaClient(model=OLLAMA_MODEL, host=OLLAMA_HOST)
    previous = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, _terminate)
        _start(llm)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            llm.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def _start(llm):
    conversation = Conversation(llm=llm, system_prompt=SYSTEM_PROMPT)
    audio_recorder = AudioRecorder(device=8)
    # The isolated ROCm launcher checks the HIP runtime before enabling this.
    rocm = os.getenv("WHISPER_ROCM") == "1"
    speech_recognizer = SpeechRecognizer(
        model_size="medium.en",
        cpu_threads=10,
        device="cuda" if rocm else "cpu",
        compute_type="float16" if rocm else "int8",
        cpu_fallback=rocm,
    )
    run_chat(conversation, audio_recorder, speech_recognizer, SpeechSynthesizer())


def run_chat(conversation, audio_recorder, speech_recognizer, speaker):
    def voice_turn(audio, *, speech_confirmed=False):
        print("Transcribing audio...")
        # Wake capture already required a positive Silero speech detection.
        text = speech_recognizer.transcribe(
            audio_recorder.resample(audio), vad_filter=not speech_confirmed
        )
        if not text:
            duration = len(audio) / audio_recorder.sample_rate
            peak = abs(audio).max() if len(audio) else 0
            print(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")
            return
        print(f"Transcription: {text}")
        spoken_reply(conversation, text, speaker)

    turn = Lock()

    def wake_turn(audio):
        with turn:
            if not wake.stop.is_set():
                voice_turn(audio, speech_confirmed=True)

    wake = WakeListener(audio_recorder, wake_turn)
    print('- Type /wake or /wake 9 to listen for "Hey Jarvis". /mute stops listening.')
    print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
    print("- Type /quit, /q to exit.")
    print("- Type /reset, /r to reset conversation.")
    print(
        "- Type /voice or /v to open push-to-talk. Hold Space or the button to speak. Esc returns here.\n"
    )

    try:
        _chat_loop(conversation, audio_recorder, voice_turn, wake, turn)
    finally:
        wake.mute()


def _chat_loop(conversation, audio_recorder, voice_turn, wake, turn):
    while True:
        user_text = input("You: ").strip()

        if not user_text:
            continue

        if is_quit_input(user_text):
            print("Goodbye!")
            break

        command, *args = user_text.split()
        if command.lower() == "/wake":
            if args:
                if len(args) != 1 or not args[0].isdecimal():
                    print("Use /wake or /wake followed by a microphone number.")
                    continue
                try:
                    wake.select_device(int(args[0]))
                except Exception as error:
                    print(f"Cannot select wake microphone: {error}")
                    continue
            wake.start()
            continue

        if user_text.lower() == "/mute":
            wake.mute()
            print("Wake listening off.")
            continue

        if is_reset_input(user_text):
            with turn:
                conversation.reset()
            print("Conversation reset.")
            continue

        if is_voice_input(user_text):
            resume = wake.active
            wake.mute()
            try:
                voice_window(audio_recorder, voice_turn)
            except Exception as error:  # noqa: BLE001 - text chat must remain available
                print(f"Voice input unavailable: {error}")
            finally:
                if resume:
                    wake.start()
            continue

        try:
            with turn:
                response = conversation.ask(user_text)
            print(f"\nAssistant: {response}\n")

        except (
            ConnectionError,
            HTTPError,
            RequestError,
            ResponseError,
            ValueError,
        ) as error:
            print(f"\nOllama error: {error}")
            print("Check that Ollama is running and your model is available.\n")
            continue


if __name__ == "__main__":
    main()
