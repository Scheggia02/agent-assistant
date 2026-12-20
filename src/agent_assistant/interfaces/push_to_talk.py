"""Focused push-to-talk session with one turn in flight at a time."""

from collections.abc import Callable
from concurrent.futures import Future

import numpy as np
import sounddevice as sd

from agent_assistant.audio.recorder import AudioRecorder

REPLY_POLL_MS = 50


def voice_window(
    recorder: AudioRecorder,
    submit: Callable[[np.ndarray], Future[None]],
    interrupt: Callable[[], None],
) -> None:
    import tkinter as tk

    window = tk.Tk()
    window.title(f"Jarvis · Mic {recorder.device if recorder.device is not None else 'default'}")
    window.resizable(False, False)
    window.configure(bg="#14191f", padx=20, pady=18)
    button = tk.Label(
        window,
        text="Hold to talk",
        font=("Sans", 15, "bold"),
        width=22,
        pady=22,
        cursor="hand2",
        bg="#91ebc9",
        fg="#12221f",
    )
    button.pack()
    tk.Label(
        window,
        text="Space or mouse   ·   Esc to exit",
        bg="#14191f",
        fg="#ccd4de",
        font=("Sans", 10),
    ).pack(pady=(12, 0))

    frames = []
    stream = pending = source = job = None

    def capture(data, count, timing, status):
        frames.append(data[:, 0].copy())

    def ready():
        button.configure(text="Hold to talk", bg="#91ebc9", cursor="hand2")

    def stop(send=False):
        nonlocal stream, source, pending, job
        if pending is not None:
            window.after_cancel(pending)
            pending = None
        if stream is None:
            return
        try:
            stream.close()
        finally:
            stream = source = None
            ready()
        if send and frames:
            job = submit(np.concatenate(frames))
            button.configure(text="Hold to interrupt", bg="#bdc9df", cursor="hand2")

            def check_reply(current=job):
                if current is not job or stream is not None:
                    return
                if current.done():
                    ready()
                else:
                    window.after(REPLY_POLL_MS, check_reply)

            window.after(REPLY_POLL_MS, check_reply)
        frames.clear()

    def start(control):
        nonlocal pending, stream, source
        # X11 can emit paired release/press events for key repeats.
        if pending is not None and source == control:
            window.after_cancel(pending)
            pending = None
        if stream is not None:
            return
        interrupt()
        try:
            stream = sd.InputStream(
                device=recorder.device,
                samplerate=recorder.sample_rate,
                channels=1,
                dtype="float32",
                callback=capture,
            )
            stream.start()
            source = control
            button.configure(text="Release to send", bg="#ffb394")
        except (sd.PortAudioError, ValueError, OSError) as exc:
            stop()
            print(f"Microphone unavailable: {exc}")

    def finish():
        nonlocal pending
        pending = None
        stop(send=True)

    def release(control):
        nonlocal pending
        if source == control and pending is None:
            if control == "mouse":
                stop(send=True)
            else:
                pending = window.after_idle(finish)

    button.bind("<ButtonPress-1>", lambda event: start("mouse"))
    button.bind("<ButtonRelease-1>", lambda event: release("mouse"))
    window.bind("<KeyPress-space>", lambda event: start("key"))
    window.bind("<KeyRelease-space>", lambda event: release("key"))
    window.bind("<FocusOut>", lambda event: stop())
    window.bind("<Escape>", lambda event: window.quit())
    window.protocol("WM_DELETE_WINDOW", window.quit)
    window.after_idle(window.focus_set)
    try:
        window.mainloop()
    finally:
        stop()
        interrupt()
        window.destroy()
