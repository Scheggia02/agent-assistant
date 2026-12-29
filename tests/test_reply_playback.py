import contextlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd

from agent_assistant.audio.playback import ReplyPlayback
from agent_assistant.audio.playback_reference import PlaybackReference
from agent_assistant.llm.reply import Reply, SpeechStream


class ReplyPlaybackTests(unittest.TestCase):
    @patch("agent_assistant.audio.playback.sd.OutputStream")
    def test_render_ahead_and_join_sentences_within_one_callback(self, stream):
        stop, second_ready = Event(), Event()
        speaker = Mock(playback=PlaybackReference())
        conversation = Mock()

        def respond(text, *, on_text, stop, typed=False):
            on_text("First. Second. ")
            return "First. Second."

        conversation.ask.side_effect = respond
        enqueue = ReplyPlayback.enqueue

        def observe(output, samples, rate):
            enqueue(output, samples, rate)
            if len(output.queue) == 2:
                second_ready.set()

        speaker.render.side_effect = [(np.ones(3), 16000), (-np.ones(4), 16000)]
        with (
            patch.object(ReplyPlayback, "enqueue", observe),
            ThreadPoolExecutor(1) as pool,
        ):
            speech = SpeechStream(speaker, self.enterContext(ThreadPoolExecutor(1)), stop)
            reply = Reply(conversation=conversation, question="Hello", speech=speech, stop=stop)
            result = pool.submit(reply.run)
            try:
                # The device hasn't consumed any audio yet.
                self.assertTrue(second_ready.wait(2))
                stream.assert_called_once()
                callback = stream.call_args.kwargs["callback"]
                out = np.zeros((5, 1))
                callback(out, 5, None, None)
                np.testing.assert_array_equal(out[:, 0], [1, 1, 1, -1, -1])
                self.assertEqual(speaker.playback.position, 2)
                with contextlib.suppress(sd.CallbackStop):
                    callback(out, 5, None, None)

                np.testing.assert_array_equal(out[:, 0], [-1, -1, 0, 0, 0])
                stream.call_args.kwargs["finished_callback"]()
                self.assertEqual(result.result(2), "First. Second.")
            finally:
                stop.set()

        stream.return_value.close.assert_called_once()
        self.assertFalse(speaker.playback.active)

    @patch("agent_assistant.audio.playback.sd.OutputStream")
    def test_temporary_starvation_then_interrupt_with_queued_audio(self, stream):
        stop = Event()
        output = ReplyPlayback(PlaybackReference(), stop)
        output.enqueue(np.ones(4), 16000)
        fill = stream.call_args.kwargs["callback"]
        block = np.zeros((4, 1))
        fill(block, 4, None, None)
        fill(block, 4, None, None)
        self.assertFalse(block.any())
        output.enqueue(np.ones(6), 16000)
        fill(block, 4, None, None)
        self.assertTrue(block.all())
        output.enqueue(np.ones(6), 16000)
        stop.set()
        self.assertFalse(output.ready())
        with self.assertRaises(sd.CallbackAbort):
            fill(block, 4, None, None)

        self.assertFalse(block.any())
        output.close()
        self.assertFalse(output.queue)
        self.assertFalse(output.reference.active)
        stream.assert_called_once()

    @patch("agent_assistant.audio.playback.sd.OutputStream")
    def test_volume_applies_to_queued_samples_without_changing_the_source(self, stream):
        reference = PlaybackReference()
        output = ReplyPlayback(reference, Event())
        samples = np.ones(12, dtype=np.float32)
        output.enqueue(samples, 16000)
        fill = stream.call_args.kwargs["callback"]
        block = np.zeros((4, 1), dtype=np.float32)
        for percent in (100, 25, 0):
            reference.volume = percent
            fill(block, 4, None, None)
            np.testing.assert_allclose(block, percent / 100)
        self.assertEqual(reference.level, 0)
        np.testing.assert_array_equal(samples, np.ones(12))
        output.stop.set()
        output.close()
