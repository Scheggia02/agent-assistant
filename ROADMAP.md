# Agent Assistant roadmap

Keep speech and inference local. Give users control over memory, access and interruptions.

## Implemented

- [x] **Interfaces** — Terminal, chat and overlay. Chat and overlay share a session, multiline input, tool feedback and approvals. Chat shows context limits and usage.
- [x] **Voice** — Manual, Wake, Live, global push-to-talk, streamed speech, wake-phrase interruption and typed follow-ups during playback.
- [x] **Identity** — Jarvis, Iris, Metis and Aegis have distinct prompts, voices, wake phrases, colours and animations. Voice Lab previews and saves blends, effects, speed and intensity.
- [x] **Tools** — Ollama tool calls, time and date, workspace files with destructive-action approvals, and web search with query refinement, snippets and links.
- [x] **Preferences** — Saved model, thinking, persona, speech, mic, volume and detection settings.

## Next, in priority order

**First milestone** — Resume yesterday’s project after restarting and suggest the next step.

- [ ] **Chat history** — Save searchable project conversations in SQLite. Resume, summarize older turns, edit and regenerate replies. Keep private sessions out of storage.
- [ ] **Memory** — Share approved facts, preferences, goals, recurring mistakes and unfinished tasks across personas. Support review, correction and deletion.
- [ ] **Conversation** — Add partial transcripts, voice interruption in Live mode and an optional wake follow-up window. Adapt pacing and detail to voice or text. Test persona behaviour and speech latency.
- [ ] **Context and permissions** — Add per-tool, app and folder controls plus action history. Access selected text, clipboard, active window and screenshots on request.
- [ ] **Research and actions** — Read full pages, cite evidence, handle unavailable sources and exclude private context from searches. Open apps, files and URLs, control media and volume, and verify results.
- [ ] **Tasks and sessions** — Persist to-dos, timers, alarms, deadlines and recurring reminders. Support timed work and study sessions with pause, resume, breaks and progress tracking.
- [ ] **Proactive help** — Schedule follow-ups without continuous inference. Make monitoring opt-in, with quiet hours, frequency limits and snooze.

## Later, when needed

- [ ] **Documents and vision** — Attach PDFs, text and images. Search notes, extract and compare information, and interpret screenshots locally.
- [ ] **Study tools** — Verify arithmetic, show expressions, render formulas and improve spoken math. Add symbolic math if needed.
- [ ] **Routines** — Combine approved actions into configurable workflows.
- [ ] **Model routing** — Benchmark automatic model and thinking selection. Keep manual overrides and local fallback. Consider trusted desktop offload or permissioned coding delegation only if justified.
