"""One output stream per reply. The device callback never waits for synthesis."""

from collections import deque
from threading import Event

import numpy as np
import sounddevice as sd

from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.audio.recorder import resample_speech

LOOKAHEAD_SENTENCES = 1
PLAYBACK_POLL_SECONDS = 0.01


class ReplyPlayback:
    def __init__(self, reference: PlaybackReference, stop: Event) -> None:
        self.reference = reference
        self.stop = stop
        self.queue = deque()
        self.stream = None
        self.finished = Event()
        self.draining = False
        self.position = 0
        self.rate = None

    def ready(self) -> bool:
        """Limit rendering to the playing sentence plus one ahead."""
        while len(self.queue) > LOOKAHEAD_SENTENCES:
            if self.finished.is_set() or self.stop.wait(PLAYBACK_POLL_SECONDS):
                return False
        return not self.stop.is_set() and not self.finished.is_set()

    def enqueue(self, samples: np.ndarray, rate: int) -> None:
        if self.stop.is_set() or not samples.size:
            return
        if self.rate is not None and rate != self.rate:
            raise ValueError("Audio sample rate changed during a reply")
        self.rate = rate
        # Prepare the echo reference on the synthesis thread, never in the callback.
        samples = samples.reshape(-1)
        reference = resample_speech(samples, rate)
        if self.stop.is_set():
            return
        self.queue.append((samples, reference))
        if self.stream is None:
            stream = sd.OutputStream(
                device=None,
                samplerate=rate,
                channels=1,
                dtype="float32",
                callback=self._fill,
                finished_callback=self.finished.set,
            )
            try:
                stream.start()
            except BaseException:
                stream.close()
                raise
            self.stream = stream

    def _fill(self, out, frames, timing, status):
        out.fill(0)
        if self.stop.is_set():
            self.reference.end()
            raise sd.CallbackAbort
        if not self.queue and not self.draining:
            self.reference.end()

        offset = 0
        # Fill across boundaries even when the next sentence starts mid-block.
        while offset < frames and self.queue:
            samples, reference = self.queue[0]
            if self.position == 0:
                assert self.rate is not None  # Set before the first block is queued.
                self.reference.begin_prepared(reference, self.rate)
            chunk = samples[self.position : self.position + frames - offset]
            out[offset : offset + len(chunk), 0] = chunk
            offset += len(chunk)
            self.position += len(chunk)
            self.reference.position = self.position
            if self.position == len(samples):
                self.queue.popleft()
                self.position = 0
        # Apply the current volume even to audio queued before the slider moved.
        out *= self.reference.gain
        if self.draining and not self.queue:
            raise sd.CallbackStop

    def close(self) -> None:
        if self.stream is None:
            return
        try:
            self.draining = True
            while not self.finished.wait(PLAYBACK_POLL_SECONDS):
                if self.stop.is_set():
                    self.stream.abort()
                    break
        finally:
            try:
                self.stream.close()
            finally:
                self.reference.end()
                self.queue.clear()
