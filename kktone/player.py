"""Performers: apply solver events to the synth, live or into a WAV file."""

from __future__ import annotations

import queue
import threading
import time
import wave

import numpy as np

from .mapping import Mapper, Targets
from .parsers import Iterate, Termination
from .synth import Synth

#: Least seconds each iteration of a replay or a WAV file sounds.
DEFAULT_PACE = 0.01


class AudioUnavailable(RuntimeError):
    """No audio output could be opened."""


class Performer:
    """Plays a sequence of solver events.

    Every iteration sounds for at least ``pace`` seconds, so a finished log is
    heard step by step. A pace of 0 is for listening to a solver as it runs:
    each iteration replaces the last the moment it arrives, so the sound never
    falls behind the solver, however fast it iterates.
    """

    def __init__(
        self, mapper: Mapper, synth: Synth, pace: float = DEFAULT_PACE, ticks: bool = True
    ):
        self.mapper = mapper
        self.synth = synth
        self.pace = pace
        self.ticks = ticks
        self.finished = False
        self.iterations = 0
        #: Set when playback was cut short by Ctrl-C.
        self.interrupted = False

    def submit(self, event: Iterate | Termination | None) -> None:
        """Hand over a parsed event; ``None`` events are ignored."""
        if event is not None:
            self._perform(event)

    def _perform(self, event: Iterate | Termination) -> None:
        if self.finished:
            return
        if isinstance(event, Iterate):
            self.iterations += 1
            self.synth.set_targets(self.mapper.iterate(event))
            if self.ticks:
                self.synth.tick(self.mapper.tick_freq(), event.quality)
            self._advance(self.pace)
        else:
            self.finished = True
            if self.iterations:
                self._play(self.mapper.cadence(event))

    def _play(self, gestures: list[tuple[Targets, float]]) -> None:
        for targets, seconds in gestures:
            self.synth.set_targets(targets)
            self._advance(seconds)

    def _advance(self, seconds: float) -> None:
        raise NotImplementedError

    def close(self, abort: bool = False) -> None:
        """Finish: fade out if the stream ended without a termination message.

        ``abort`` drops events not yet played (live playback queues them).
        """
        if not self.finished and self.iterations:
            self.finished = True
            self._play(self.mapper.fade_out())


class LivePerformer(Performer):
    """Plays through the default audio output with ``sounddevice``.

    Events go through a queue to a worker thread, so reading the solver's
    output never waits on the audio.
    """

    def __init__(self, *args, device=None, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            import sounddevice as sd

            # The raw stream, because OutputStream wraps each buffer in a way that
            # NumPy 2.5 deprecates.
            self._stream = sd.RawOutputStream(
                samplerate=self.synth.sr,
                channels=1,
                dtype="float32",
                device=device,
                blocksize=512,
                latency="low",
                callback=self._callback,
            )
        except Exception as err:  # PortAudio missing, or no such device
            raise AudioUnavailable(
                f"cannot open an audio output ({err}); use --wav to render to a file instead"
            ) from err
        self._queue: queue.Queue = queue.Queue()
        self._aborting = threading.Event()
        self._stream.start()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _callback(self, outdata, frames, time_info, status):
        outdata[:] = self.synth.render(frames).tobytes()

    def _run(self):
        while (event := self._queue.get()) is not None:
            if not self._aborting.is_set():
                self._perform(event)
        if self._aborting.is_set():
            # A quick fade rather than a click.
            self.synth.set_targets(self.mapper.quick_fade())
            time.sleep(0.25)
        else:
            Performer.close(self)

    def submit(self, event):
        if event is not None:
            self._queue.put(event)

    def _advance(self, seconds):
        # Waits like time.sleep, but an abort wakes it at once.
        self._aborting.wait(seconds)

    def _abort(self):
        self.interrupted = True
        self._aborting.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(None)

    def close(self, abort=False):
        """Play out what is queued, or cut it short on ``abort`` or Ctrl-C."""
        if abort:
            self._abort()
        else:
            self._queue.put(None)
        # Join in short waits: on Windows a join without a timeout cannot be
        # interrupted by Ctrl-C, and a long log at a slow pace can queue minutes.
        try:
            while self._worker.is_alive():
                self._worker.join(0.1)
        except KeyboardInterrupt:
            self._abort()
            while self._worker.is_alive():
                self._worker.join(0.1)
        time.sleep(0.1)
        self._stream.stop()
        self._stream.close()


class WavPerformer(Performer):
    """Renders to a 16-bit mono WAV file instead of playing."""

    def __init__(self, *args, path: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = path
        self._blocks: list[np.ndarray] = []
        self._carry = 0.0

    def _advance(self, seconds):
        exact = seconds * self.synth.sr + self._carry
        n = int(exact)
        self._carry = exact - n
        for start in range(0, n, 512):
            self._blocks.append(self.synth.render(min(512, n - start)))

    def close(self, abort=False):
        super().close(abort)
        self._advance(0.1)
        audio = np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(self.path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.synth.sr)
            w.writeframes(pcm.tobytes())
