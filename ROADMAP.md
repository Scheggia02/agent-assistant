# Agent Assistant roadmap

Build a local voice and text companion for work and study. Keep speech and inference local, share one conversation across both modes, and let the user control file access, memory and interruptions.

## Phase 1 — Tool calling

- [ ] Connect Ollama tool calls to Python functions for time, timers, session status and file operations.
- [ ] Validate arguments, restrict files to approved folders and ask before overwriting or deleting anything.

**Done when** the assistant can read a note, save a new summary and report whether it succeeded.

## Phase 2 — Persistent memory

- [ ] Store preferences, goals, session summaries, recurring mistakes and unfinished tasks in SQLite.
- [ ] Let the user review, correct and delete memories.

**Done when** the assistant can resume yesterday’s work after a restart.

## Phase 3 — Work and study sessions

- [ ] Start, pause, resume and end sessions with a goal and time limit.
- [ ] Schedule breaks and check-ins, then save progress and the next step.

**Done when** a study session runs on timers without continuous model inference.

## Phase 4 — Web research

- [ ] Search on request, read relevant pages and summarize findings with source links.
- [ ] Keep private notes out of search queries. Never let web content authorize local actions.

**Done when** the assistant can answer a current question and show where the answer came from.

## Phase 5 — Natural conversation

- [ ] Stream Pocket TTS audio, try partial speech recognition and improve interruptions.
- [ ] Support follow-up questions without repeating the wake phrase during a configurable window.
- [ ] Adapt pacing and tone to the conversation.

**Done when** the user can ask, interrupt and follow up naturally. Measure time to first audio and gaps between sentences.

## Phase 6 — Proactive assistance

- [ ] Offer reminders and encouragement based on deadlines, session progress and unfinished tasks.
- [ ] Make inactivity detection opt-in. Respect quiet hours, check-in frequency and snooze requests.

**Done when** the assistant checks in at agreed times and stays quiet when asked.

## Later options

- Route harder questions to a larger model on the desktop, with local fallback on the laptop.
- Delegate complex coding tasks to an existing agent harness with explicit permissions.
