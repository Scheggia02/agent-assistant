"""Focused push-to-talk session with one turn in flight at a time."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sounddevice as sd

from agent_assistant.audio import AudioRecorder


def voice_window(recorder: AudioRecorder, on_audio) -> None:
    import tkinter as tk

    window = tk.Tk()
    window.title("Jarvis")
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

    def check_reply():
        nonlocal job
        if not job.done():
            window.after(50, check_reply)
            return
        if error := job.exception():
            print(f"Voice turn failed: {error}")
        job = None
        ready()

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
            button.configure(text="Responding…", bg="#bdc9df", cursor="watch")
            job = pool.submit(on_audio, np.concatenate(frames))
            window.after(50, check_reply)
        frames.clear()

    def start(control):
        nonlocal pending, stream, source
        if job is not None:
            return
        # X11 can emit paired release/press events for key repeats.
        if pending is not None and source == control:
            window.after_cancel(pending)
            pending = None
        if stream is not None:
            return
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
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            window.mainloop()
        finally:
            stop()
            window.destroy()
