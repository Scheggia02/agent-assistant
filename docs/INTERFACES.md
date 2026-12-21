# Interfaces and implementation walkthrough

Choose a mode at launch. All three use the same local engines and saved preferences.
Each process owns its own in-memory conversation. Closing it clears that history.

| Mode | How to use it |
| --- | --- |
| CLI (default) | `/v`, `/voice` and `/talk` record in the terminal. Enter sends the recording. Ctrl+C cancels it. |
| Voice overlay (`--overlay`) | Hold the mic and release to send. Click the centre during a reply to interrupt. Drag the centre to move. |
| Desktop chat (`--gui`) | Type and press Enter or hold the talk button. Stop or Escape interrupts. New chat clears history and keeps the selected model and persona. |

## Using the overlay while working

The pill requests always-on-top placement without taking keyboard focus.
It uses no global shortcuts. The microphone stays off until you press it
or select a listening mode. A right-click or the dots open the menu.
Choose **Wake word** to listen for the active persona's phrase, or **Live
conversation** for automatic turn taking. **Mute microphone** stops hands-free
input. The hold button temporarily pauses and restores the current listener.

The label shows what is happening. Blue bars track microphone audio during
recording, green bars track speech playback, and violet animation indicates
transcription or thinking. Amber marks tool use. Open chat for error details.
Only levels reach the waveform. The pill never displays the transcript.

**Open chat** and **Open overlay** switch views in the same process, including
during a reply. The chat continues receiving streamed text while hidden.
Opening the overlay enables speech for the session. Use **Speak replies**
in chat to change your saved preference.

The application saves the position on switching back to chat or quitting
where the desktop supports coordinates. On native Wayland the compositor
controls placement and stacking. Use a compositor window rule for persistent
placement if available. Saved coordinates outside all connected screens are ignored.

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

1. [Entry point](../src/agent_assistant/__main__.py) selects the view. Only
   desktop launches import PySide6. The Radeon launcher
   forwards the mode when restarting Python.
2. [Application](../src/agent_assistant/application.py) loads preferences and
   validates the model. One worker serializes desktop and voice requests and
   a separate worker renders speech. [Recording](../src/agent_assistant/audio/recorder.py)
   copies microphone frames before the audio callback reuses the buffer.
3. [Conversation](../src/agent_assistant/llm/conversation.py) receives typed text
   or Whisper's transcript. It reserves space for the reply and tool definitions
   and keeps recent, complete pairs. Direct commands bypass inference.
4. [OllamaClient](../src/agent_assistant/llm/ollama_client.py) sends supported
   options and collects native calls while streaming text. Cancellation is checked
   before inference, on every chunk, before tool execution and before committing
   history. A blocked network read may still need to return or time out.
5. [Tools](../src/agent_assistant/tools/) validate a single read-only operation.
   The calculator walks an allowlisted syntax tree using exact fractions.
   The local clock reads the system timezone. The result goes straight to the
   user, avoiding a second generation and preserving the computed number.
6. [Reply](../src/agent_assistant/llm/reply.py) sends text to the active
   [output](../src/agent_assistant/interfaces/output.py) and complete sentences
   to optional speech synthesis. The [desktop](../src/agent_assistant/interfaces/desktop.py)
   polls a queue so only the Qt thread updates widgets. The
   [overlay](../src/agent_assistant/interfaces/overlay.py) samples the latest
   recording and the existing echo reference. The [chat](../src/agent_assistant/interfaces/chat.py)
   accepts plain text and holds the visible transcript.

## Manual checks

- In the CLI, try `/calc 0.1 + 0.2`, `/calc 1/0` and `/time`. Expect 0.3,
  a helpful error and the local clock. Try a spoken calculation and compare
  the displayed expression with what you asked.
- With another application focused, hold the overlay mic and release it.
  Interrupt a reply, then open chat and check the transcript. Test wake,
  live and mute. Confirm dragging works with your window manager.
- In the GUI, send a message, switch personas and ask a follow-up. Toggle
  speech, then use New chat and confirm the transcript clears.

File management, persistent chat history and tool configuration remain future work.
