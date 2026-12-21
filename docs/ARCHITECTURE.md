# Architecture

Run `python -m agent_assistant` to start the [CLI](../src/agent_assistant/interfaces/cli.py).
[Application](../src/agent_assistant/application.py) coordinates the conversation,
microphone and voice workers.

```mermaid
flowchart LR
    Mic[Microphone] --> Whisper
    Whisper --> Conversation
    Text[Typed input] --> Conversation
    Conversation -->|Direct command| Tools
    Conversation --> Ollama
    Ollama -->|Native call| Tools
    Tools --> Reply
    Ollama --> Reply[Streaming reply]
    Reply --> View[CLI or desktop]
    Reply --> TTS[Optional speech]
```

## Where to make changes

| Package | Responsibility |
| --- | --- |
| [interfaces](../src/agent_assistant/interfaces/) | Headless CLI, Qt status pill and Qt chat sharing an output contract |
| [audio](../src/agent_assistant/audio/) | Capture, resampling, wake and live detection, playback and echo suppression |
| [speech](../src/agent_assistant/speech/) | Whisper, Pocket TTS, Kokoro, text preparation and voice effects |
| [llm](../src/agent_assistant/llm/) | Ollama requests, conversation history and streaming replies |
| [tools](../src/agent_assistant/tools/) | Local arithmetic, clock, schemas and argument validation |
| [personas](../src/agent_assistant/personas/) | Personalities, voices and wake phrases |

[Project defaults](../src/agent_assistant/config.py) and
[audio settings](../src/agent_assistant/audio/config.py) are separate.
[Preferences](../src/agent_assistant/preferences.py) saves explicit choices to
`data/preferences.json`. [Hardware setup](../src/agent_assistant/hardware.py)
runs before the speech engines load.

## How a turn works

- **Input.** Manual input uses the terminal or a window. Wake and live modes share a
  listener. Live mode ignores input during replies to avoid recording its own voice.
- **Conversation.** The active persona supplies the system prompt. Recent complete
  turns are kept in memory within the model's context budget. Interrupted
  replies stay out of history.
- **Output.** The active view displays incoming text. A speech worker renders
  complete sentences while the next part of the reply is generated.

See the [implementation walkthrough](INTERFACES.md).
