# Interfaces and implementation walkthrough

Choose a mode at launch. All three use the same local engines and saved preferences.
Each process owns its own in-memory conversation. Closing it clears that history.

| Mode | How to use it |
| --- | --- |
| CLI (default) | `/v`, `/voice` and `/talk` record in the terminal. Enter sends the recording. Ctrl+C cancels it. |
| Floating overlay (`--overlay`) | Click the keyboard to type or hold the mic and release to send. Click the centre during a reply to interrupt. Drag the centre to move. |
| Desktop chat (`--gui`) | Press Enter to send, Shift+Enter for a new line or click the mic to start and click again to send. Stop or Escape cancels. Closing chat quits. New chat clears history and keeps the selected model and persona. |

## Using the overlay while working

The overlay requests always-on-top placement and takes keyboard focus only
when you open the editor. Click the keyboard beside the mic to open it.
Shift+Enter starts a new line. The editor grows to five lines, then scrolls.
Press Enter or click the send arrow to submit. Esc, the down arrow
or clicking outside closes the editor. If a voice recording starts, the
editor also closes. Unsent text stays in the overlay for the session,
separate from any draft in chat.

A right-click or the dots open the menu. On Linux, **Global push-to-talk**
requests a desktop shortcut for the running session. Hold the assigned keys
to record and release to send. The shortcut is shared with chat and stays
off until you enable it. The on-screen mic also works independently.
Choose **Wake word** to listen for the active persona's phrase, or **Live**
for automatic turn taking. **Manual** stops hands-free
input. The hold button temporarily pauses and restores the current listener.

In the expanded overlay, the left side shows the current state and audio
levels. The right side follows the current turn.

| State | What you see |
| --- | --- |
| Thinking | A short preview of the typed question or final Whisper transcript. |
| Speaking | The opening words of the answer. |
| Silent reply | Up to three lines of the answer beside the mic and keyboard. Click the text to open chat. |
| Error | An explanation of what went wrong. |

While a regular answer streams, the preview shows its latest words.
The overlay shrinks when speech ends. With speech off, the answer stays
visible for eight seconds. Start a voice or text follow-up at any time
during the preview. The timer never closes an open editor.

**Open chat** and **Overlay** switch views in the same process, including
during a reply. The chat continues receiving streamed text while hidden.
Both views respect **Speak replies** in Settings, including during voice input.

Drag the overlay to move it for this session. The app does not save its size or
position. On native Wayland the compositor controls placement and stacking.

## Using the CLI without watching the screen

Select a microphone with `/mic` if needed. Use `/talk`, wait for the high
tone, speak, then press Enter. Ctrl+C cancels the recording or interrupts
the submitted voice turn while waiting. The lower tone confirms submission.
Spoken replies turn on for the session. Two low tones signal a voice error.
If cues cannot play, the terminal prints a warning and keeps working.

With `/wake`, a rising pair confirms listening. Say the persona's wake phrase,
wait for the high tone, then ask a question. Repeat the phrase to interrupt.
With `/live`, wait for the high tone before each turn. The listener ignores
input during replies. A falling pair confirms `/mute`.

## Follow a request through the code

1. [The launcher](../src/agent_assistant/__main__.py) selects the interface.
   Only desktop launches import PySide6. [Application.start](../src/agent_assistant/application.py)
   restores preferences and checks the [model selection order](MODELS.md).
2. The CLI and chat call `submit_text`. Manual capture, wake and live modes
   call `submit_voice`. Both go through `_queue_turn`, which cancels the last
   turn and queues the new one with its own stop event.
3. For voice, `_process_voice_request` calls `_transcribe_recording`. The first recording loads
   [Whisper](../src/agent_assistant/speech/recognizer.py). A nonempty
   transcript joins typed input at `_generate_reply`.
4. [Reply.run](../src/agent_assistant/llm/reply.py) calls
   [Conversation.ask](../src/agent_assistant/llm/conversation.py).
   `_build_messages` keeps the persona prompt, recent complete exchanges
   that fit the context budget, and the current question.
5. [OllamaClient.chat](../src/agent_assistant/llm/ollama_client.py) streams
   chunks through `on_text` to `Reply.receive`. The terminal prints them.
   The [desktop](../src/agent_assistant/interfaces/desktop.py) queues them for
   the Qt thread. Each poll collects updates, resolves the current state and
   refreshes both views.
6. With speech enabled, `SpeechStream` queues sentences for
   [SpeechSynthesizer](../src/agent_assistant/speech/synthesizer.py).
   `_get_model` loads the engine on demand. A speech failure leaves the
   text answer available and a failed load can be retried on the next turn.

Cancellation is checked before generation, while streaming and before saving
history. A blocked read or model load can still take time to return. A
completed exchange remains in history if you interrupt only its playback.

The desktop controller owns preview timing and keeps only the opening and
latest words for the overlay. Both windows use the same assistant states.
The chat header and overlay share a small indicator in the selected persona's
colour. It gently pulses while waiting for a wake phrase, shows three moving
dots while thinking and a moving light during tool calls. During recording
and playback the bars follow the audio level. Errors pulse red once. The
indicator stays still when ready or muted.
The output method `tool_activity(name, detail)` can show a future tool's public
name and a short description. It does not execute commands.

## Manual checks

- In the CLI, use `/talk` to record a question. Press Enter to submit it,
  then type a follow-up to check shared conversation history.
- With another application focused, hold the overlay mic and release it.
  Interrupt a reply, then open chat and check the transcript. Test wake,
  live and mute. Confirm dragging works with your window manager.
- In the GUI, send a message, switch personas and ask a follow-up. Toggle
  speech, then use New chat and confirm the transcript clears.

File management and persistent chat history remain future work.
