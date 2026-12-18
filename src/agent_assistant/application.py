from agent_assistant.hardware import whisper_backend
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



class Application:
    def __init__(self, interrupt):
        self.llm = OllamaClient(model=OLLAMA_MODEL, host=OLLAMA_HOST)
        self.interrupt = interrupt
        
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
            text = self.speech_recognizer.transcribe(
                self.audio_recorder.resample(audio), vad_filter=not speech_confirmed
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
    def submit(self, audio, *, speech_confirmed=False):
        nonlocal cancelled
        self.interrupt()
        cancelled = Event()
        return worker.submit(voice_turn, audio, cancelled, speech_confirmed)
    
    def wake_turn(self, audio):
        if not self.wake.stop.is_set():
            return self.submit(audio, speech_confirmed=True)

    def start(self):
        self.conversation = Conversation(llm=self.llm, system_prompt=SYSTEM_PROMPT)
        self.audio_recorder = DefaultAudioRecorder()
        
        backend = whisper_backend()    
        gpu = backend != "CPU"
        precision = "float16" if gpu else "int8"
        print(f"Whisper model: {TURBO_MODEL} | {backend} {precision} | {WHISPER_THREADS} CPU threads")
        self.speech_recognizer = SpeechRecognizer(
            cpu_threads=WHISPER_THREADS,
            device="cuda" if gpu else "cpu",
            compute_type=precision,
            cpu_fallback=gpu,
        )
        self.speech_synthesizer = SpeechSynthesizer()
        self.wake_listener = WakeListener(
            self.audio_recorder, self.wake_turn, self.interrupt, playback=getattr(self.speech_synthesizer, "playback", None)
        )
        self.manual_audio_rec = AudioRecorder(None, sample_rate=self.audio_recorder.sample_rate)
        
    def stop(self):
        self.llm.close()
        self.wake.mute()
        interrupt()