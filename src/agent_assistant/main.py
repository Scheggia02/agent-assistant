import signal
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

from httpx import HTTPError
from ollama import RequestError, ResponseError
from sounddevice import PortAudioError

from agent_assistant.audio import AudioRecorder
from agent_assistant.audio_config import PUSH_TO_TALK_MIC, WAKE_MIC, WHISPER_THREADS
from agent_assistant.config import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    PERSONAS,
    SYSTEM_PROMPT,
    system_prompt,
)
from agent_assistant.conversation import Conversation
from agent_assistant.hardware import whisper_backend
from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.speech_recognizer import TURBO_MODEL, SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.spoken_reply import spoken_reply
from agent_assistant.terminal import status, stream_reply
from agent_assistant.voice_effects import EFFECTS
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
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue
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
    audio_recorder = AudioRecorder(device=WAKE_MIC)
    backend = whisper_backend()
    gpu = backend != "CPU"
    precision = "float16" if gpu else "int8"
    print(f"Whisper model: {TURBO_MODEL} | {backend} {precision} | {WHISPER_THREADS} CPU threads")
    speech_recognizer = SpeechRecognizer(
        cpu_threads=WHISPER_THREADS,
        device="cuda" if gpu else "cpu",
        compute_type=precision,
        cpu_fallback=gpu,
    )
    run_chat(conversation, audio_recorder, speech_recognizer, SpeechSynthesizer())


def run_chat(conversation, audio_recorder, speech_recognizer, speaker):
    turn = Lock()
    cancelled = Event()

    def interrupt():
        cancelled.set()

    def voice_turn(audio, stop, speech_confirmed):
        with turn:
            if stop.is_set():
                return
            try:
                process(audio, stop, speech_confirmed)
            except Exception as error:  # noqa: BLE001 - report worker failures to the CLI
                if not stop.is_set():
                    print(f"Voice turn failed: {error}")

    def process(audio, stop, speech_confirmed):
        with status("Transcribing..."):
            # Wake capture already required a positive Silero speech detection.
            text = speech_recognizer.transcribe(
                audio_recorder.resample(audio), vad_filter=not speech_confirmed
            )
        if stop.is_set():
            return
        if not text:
            duration = len(audio) / audio_recorder.sample_rate
            peak = abs(audio).max() if len(audio) else 0
            print(f"Whisper returned no text ({duration:.2f}s, peak {peak:.4f}).")
            return
        print(f"Transcription: {text}")
        spoken_reply(conversation, text, speaker, stop)

    # Both input modes can interrupt while this single worker owns inference.
    def submit(audio, *, speech_confirmed=False):
        nonlocal cancelled
        interrupt()
        cancelled = Event()
        return worker.submit(voice_turn, audio, cancelled, speech_confirmed)

    def wake_turn(audio):
        if not wake.stop.is_set():
            return submit(audio, speech_confirmed=True)

    wake = WakeListener(
        audio_recorder, wake_turn, interrupt, playback=getattr(speaker, "playback", None)
    )
    print('- Type /wake or /wake 9 to listen for the selected name. /mute stops listening.')
    print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
    print("- Type /quit, /q to exit.")
    print("- Type /reset, /r to reset conversation.")
    print("- Type /effect to see Pocket TTS filters.")
    print("- Type /persona to choose Jarvis, TARS or Iris.")
    print(
        "- Type /voice or /v to open push-to-talk. Hold Space or the button to speak. Esc returns here.\n"
    )

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            _chat_loop(conversation, audio_recorder, submit, wake, turn, interrupt, speaker)
        finally:
            wake.mute()
            interrupt()


def _chat_loop(conversation, audio_recorder, submit, wake, turn, interrupt, speaker):
    current = "jarvis"
    manual = AudioRecorder(device=PUSH_TO_TALK_MIC, sample_rate=audio_recorder.sample_rate)
    while True:
        user_text = input("You: ").strip()

        if not user_text:
            continue

        if is_quit_input(user_text):
            print("Goodbye!")
            break

        command, *args = user_text.split()
        if command.lower() == "/effect":
            key = " ".join(args).upper()
            if key in EFFECTS:
                speaker.effect = key
            else:
                print(" | ".join(f"/effect {code} {name}" for code, name in EFFECTS.items()))
            print(f"Pocket TTS effect {speaker.effect} — {EFFECTS[speaker.effect]}")
            continue

        if command.lower() == "/persona":
            key = " ".join(args).lower()
            if key not in PERSONAS:
                for name, profile in PERSONAS.items():
                    marker = "*" if name == current else " "
                    print(f"{marker} /persona {name}  {profile.description}  ({profile.wake_phrase})")
                continue
            profile = PERSONAS[key]
            if key != current:
                interrupt()
                with turn:
                    try:
                        speaker.select_voice(profile)
                    except (OSError, ValueError) as error:
                        print(f"Keeping {PERSONAS[current].name}. {error}")
                        continue
                    conversation.set_system_prompt(system_prompt(key))
                    current = key
                wake.set_persona(profile)
            print(f"{profile.name} selected. Say “{profile.wake_phrase}” in wake mode.")
            continue

        if command.lower() == "/wake":
            if args:
                if len(args) != 1 or not args[0].isdecimal():
                    print("Use /wake or /wake followed by a microphone number.")
                    continue
                try:
                    wake.select_device(int(args[0]))
                except (ValueError, OSError, RuntimeError, PortAudioError) as error:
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

        if is_voice_input(command):
            if args:
                if len(args) != 1 or not args[0].isdecimal():
                    print("Use /v or /v followed by a microphone number.")
                    continue
                manual.device = int(args[0])
            resume = wake.active
            wake.mute()
            try:
                interrupt()
                print(f"Push-to-talk mic {manual.device if manual.device is not None else 'default'}. Use /v <number> to switch.")
                voice_window(manual, submit, interrupt)
            except Exception as error:  # noqa: BLE001 - text chat must remain available
                print(f"Voice input unavailable: {error}")
            finally:
                if resume:
                    wake.start()
            continue

        try:
            with turn:
                stream_reply(conversation, user_text)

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
