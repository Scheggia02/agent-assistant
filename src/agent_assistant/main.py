import signal
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

from agent_assistant.application import Application
from httpx import HTTPError
from ollama import RequestError, ResponseError
from sounddevice import PortAudioError

from agent_assistant.audio import AudioRecorder, DefaultAudioRecorder
from agent_assistant.audio_config import WHISPER_THREADS
from agent_assistant.config import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    PERSONAS,
    SYSTEM_PROMPT,
    system_prompt,
)
from agent_assistant.conversation import Conversation

from agent_assistant.ollama_client import OllamaClient
from agent_assistant.push_to_talk import voice_window
from agent_assistant.speech_recognizer import TURBO_MODEL, SpeechRecognizer
from agent_assistant.speech_synthesizer import SpeechSynthesizer
from agent_assistant.spoken_reply import spoken_reply
from agent_assistant.terminal import status, stream_reply
from agent_assistant.voice_effects import EFFECTS
from agent_assistant.wake import WakeListener
from agent_assistant.input_resolver import EInputType, resolve_input

def _terminate(signum, _):
    # Unwind the CLI even when blocked in input() on terminal closure.
    raise SystemExit(128 + signum)

def main():
    print("Starting local robot assistant...")

    application = Application()
    application.start()
    # Start Loop
    run_chat(application)
    # End Loop
    application.stop()

def run_chat(application):
    user_turn_state = Lock()
    cancelled = Event()

    def interrupt():
        cancelled.set()

    def voice_turn(audio, stop, speech_confirmed):
        with user_turn_state:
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

    print('- Type /wake or /wake 9 to listen for the selected name. /mute stops listening.')
    print(f"Ollama model: {OLLAMA_MODEL} | Host: {OLLAMA_HOST}")
    print("- Type /quit, /q to exit.")
    print("- Type /reset, /r to reset conversation.")
    print("- Type /effect to see Pocket TTS filters.")
    print("- Type /persona to choose Jarvis, TARS or Iris.")
    print(
        "- Type /voice or /v to open push-to-talk. Hold Space or the button to speak. Esc returns here.\n"
    )

    with ThreadPoolExecutor(max_workers=1) as _:
        try:
            _chat_loop(application, user_turn_state, interrupt)
        finally:
           interrupt()


def _chat_loop(application, user_turn, interrupt):
    current = "jarvis"
    manual_audio_rec = application.manual_audio_rec
    speaker = application.speech_synthesizer 
    wake = application.wake
    
    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue

        _, *args = user_text.split()
        user_input = resolve_input(user_text)
        match user_input:
            case EInputType.QUIT:
                print("Goodbye!")
                return
            case EInputType.TERMINATE:
                _terminate(0, None)
                return
            case EInputType.RESET_CHAT:
                with user_turn:
                    application.reset_chat()
                print("Conversation reset.")
                continue
                
            case EInputType.PUSH_TO_TALK:
                if args:
                    if len(args) != 1 or not args[0].isdecimal():
                        print("Use /v or /v followed by a microphone number.")
                        continue
                    manual_audio_rec.device = int(args[0])
                    
                resume = wake.active
                wake.mute()
                try:
                    interrupt()
                    print(f"Push-to-talk mic {manual_audio_rec.device if manual_audio_rec.device is not None else 'default'}. Use /v <number> to switch.")
                    voice_window(manual_audio_rec, submit, interrupt)
                except Exception as error:  # noqa: BLE001 - text chat must remain available
                    print(f"Voice input unavailable: {error}")
                finally:
                    if resume:
                        wake.start()
                continue
                
            case EInputType.EFFECTS:
                key = " ".join(args).upper()
                if key in EFFECTS:
                    speaker.effect = key
                else:
                    print(" | ".join(f"/effect {code} {name}" for code, name in EFFECTS.items()))
                print(f"Pocket TTS effect {speaker.effect} — {EFFECTS[speaker.effect]}")
                continue

            case EInputType.PERSONALITY:
                key = " ".join(args).lower()
                if key not in PERSONAS:
                    for name, profile in PERSONAS.items():
                        marker = "*" if name == current else " "
                        print(f"{marker} /persona {name}  {profile.description}  ({profile.wake_phrase})")
                    continue
                    
                profile = PERSONAS[key]
                if key != current:
                    interrupt()
                    with user_turn:
                        try:
                            speaker.select_voice(profile)
                        except (OSError, ValueError) as error:
                            print(f"Keeping {PERSONAS[current].name}. {error}")
                            continue
                        application.conversation.set_system_prompt(system_prompt(key))
                        current = key
                    wake.set_persona(profile)
                print(f"{profile.name} selected. Say “{profile.wake_phrase}” in wake mode.")
                continue

            case EInputType.WAKE:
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
                
            case EInputType.MUTE:
                wake.mute()
                print("Wake listening off.")
                continue
                
            case EInputType.PROMPT:
                try:
                    with user_turn:
                        #stream_reply(conversation, user_text)
                        spoken_reply(application.conversation, user_text, speaker, None)   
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
                continue

            case _:
                continue

        

if __name__ == "__main__":
    main()
