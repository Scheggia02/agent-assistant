# Architecture

The terminal, overlay and chat all use [Application](../src/agent_assistant/application.py).
Each running process has one conversation, one serial turn worker and a
separate worker for speech synthesis.

## When each model runs

| Trigger | Work performed |
| --- | --- |
| Start any interface | Discover installed models with `list` and check candidate metadata with `show`. No chat generation or voice model loading. |
| Type a question | Send the question and recent complete exchanges to Ollama. |
| Hold the mic or use `/v` | Capture audio. Sending the recording triggers Whisper with its speech filter enabled. Cancelling the recording skips Whisper. |
| Enable `/wake` | Sherpa detects the persona's phrase. Silero detects the end of the question. |
| Enable `/live` | Silero detects speech and pauses. The listener ignores input during replies and playback. |
| Finish a wake or live recording | Whisper transcribes it without repeating Silero's speech check. Empty transcripts stop here. |
| Receive a speakable sentence with speech enabled | The speech worker loads Pocket or Kokoro on first use and queues audio for playback. |
| Change persona | Update the prompt, wake phrase and voice. A loaded engine is reused when compatible. Switching engines after first use loads the replacement on the speech worker. |

The launcher can probe GPU support before the interface opens. Whisper
chooses its backend when the first recording reaches the turn worker.
Opening the overlay enables speech for the session and leaves the mic off
unless a listening mode is already active.

## How a turn works

```mermaid
flowchart TD
    A["submit_text"] --> Q["One turn worker"]
    B["submit_voice"] --> Q
    Q -->|Recording| W["Whisper"]
    W -->|Empty or cancelled| X["Stop"]
    W -->|Transcript| R["Reply.run"]
    Q -->|Text| R
    R --> C["Conversation.ask"]
    C --> L["OllamaClient.chat"]
    L -->|Text chunks| V["Reply.receive"]
    V --> D["Terminal or Qt"]
    V -->|Speech enabled| S["Speech worker"]
    L -->|Success| H["Save complete exchange"]
    L -->|Error or cancellation| X
```

A new submission interrupts the previous turn. Skipping playback leaves
text generation running. The CLI can accept the next typed question while
audio plays. Desktop and voice turns wait for playback to finish so their
listening and speaking indicators stay in sync.

## Where to make changes

| Package | Responsibility |
| --- | --- |
| [interfaces](../src/agent_assistant/interfaces/) | Headless CLI, Qt status pill and Qt chat sharing an output contract |
| [audio](../src/agent_assistant/audio/) | Capture, resampling, wake and live detection, playback and echo suppression |
| [speech](../src/agent_assistant/speech/) | Whisper, Pocket TTS, Kokoro, text preparation and voice effects |
| [llm](../src/agent_assistant/llm/) | Ollama requests, conversation history and streaming replies |
| [personas](../src/agent_assistant/personas/) | Personalities, voices and wake phrases |

[Project defaults](../src/agent_assistant/config.py) and
[audio settings](../src/agent_assistant/audio/config.py) are separate.
[Preferences](../src/agent_assistant/preferences.py) saves explicit choices to
`data/preferences.json`. [Hardware setup](../src/agent_assistant/hardware.py)
runs before the speech engines load.

See [model selection](MODELS.md) and the [implementation walkthrough](INTERFACES.md).
