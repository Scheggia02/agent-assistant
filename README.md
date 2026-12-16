## Text chat

With Ollama running locally and `qwen3:4b` installed, run
`uv run python -m agent_assistant`. Type `/quit` to exit.

The CLI reads `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and
`OLLAMA_MODEL` (default `qwen3:4b`) from the environment. It contacts
Ollama on the first message. If a request fails or the reply is empty,
you can retry without adding the failed turn to the conversation.

Run the offline tests with `uv run python -m unittest discover -s tests -v`.

## Planned voice pipeline

- Microphone (Input)
- Wake Word (openWakeWord)
- Speech Recognition (faster-whisper)
- Assistant / Conversation Manager
- Ollama (llm)
- Text-to-speech + Speaker (Piper TTS)
