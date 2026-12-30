# Agent Assistant roadmap

Keep speech and inference local. Give users control over memory, access and interruptions.

## Implemented

- [x] **Interfaces** — Terminal, chat and overlay. Chat and overlay share a session, multiline input, tool feedback and approvals. Chat shows context limits and usage.
- [x] **Voice** — Manual, Wake, Live, global push-to-talk, streamed speech, and typed follow-ups during playback. Interrupt a reply by speaking in Live mode or saying the wake phrase in Wake mode.
- [x] **Identity** — Jarvis, Iris, Metis and Aegis have distinct prompts, voices, wake phrases, colours and animations. Voice Lab previews and saves blends, effects, speed and intensity.
- [x] **Tools** — Ollama tool calls, time and date, workspace files with destructive-action approvals, and web search with query refinement, snippets and links.
- [x] **Preferences** — Saved model, thinking, persona, speech, mic, volume and detection settings.

## Next, in priority order

**First milestone** — After a restart, recall yesterday’s project decisions, reopen the relevant chat and suggest the next unfinished step.

- [ ] **Persistent memory** — Store approved facts, preferences, goals and project progress in local SQLite. Share decisions and unfinished work across personas. Let users review, correct and delete memories.
- [ ] **Chat history** — Save searchable conversations by project in SQLite. Resume chats, summarize older exchanges, edit messages and regenerate replies. Keep private sessions out of history and memory.
- [ ] **Tasks and calendar** — Save to-dos, timers, alarms, deadlines and recurring reminders. Check availability and schedule appointments. Support work and study sessions with breaks, pause, resume and progress tracking.
- [ ] **Context and permissions** — Use selected text, clipboard contents, active windows and screenshots on request. Add per-tool, app and folder permissions and an action log.
- [ ] **Research and actions** — Read full pages, cite sources, handle inaccessible sites and keep private context out of searches. Open apps and URLs, organize files, control media and volume, and verify results.
- [ ] **Proactive help** — Schedule follow-ups and monitor selected jobs or app events without continuous inference. Report completion or failure and revisit unfinished work. Make monitoring opt-in with quiet hours, frequency limits and snooze.
- [ ] **Personalization** — Notice recurring habits, preferences and mistakes. Ask before remembering patterns or suggesting a new routine.
- [ ] **Conversation and personas** — Ask useful follow-up questions, revisit open topics and distinguish thinking aloud from a request. Test how each persona handles the same situation, including when to challenge assumptions or offer next steps.
- [ ] **Voice interaction** — Add partial transcripts and an optional follow-up window after a wake request. Adapt pacing and detail to speech or text. Measure latency and test interruptions with real speaker echo.

## Later, when needed

- [ ] **Documents and vision** — Attach PDFs, text and images. Search notes, extract and compare information, and interpret screenshots locally.
- [ ] **Study tools** — Verify arithmetic, show expressions, render formulas and improve spoken math. Add symbolic math if needed.
- [ ] **Routines** — Combine approved actions into configurable workflows.
- [ ] **Model routing** — Benchmark automatic model and thinking selection. Keep manual overrides and local fallback. Consider trusted desktop offload or permissioned coding delegation only if justified.
