"""Use kktone from Python, without parsing any output.

Example
-------
>>> from kktone import Sonifier
>>> with Sonifier(feas_tol=1e-6, opt_tol=1e-6) as tone:   # doctest: +SKIP
...     for k in range(n_iter):
...         tone.update(feasibility=viol[k], optimality=kkt[k])
...     tone.finish(success=True)
"""

from __future__ import annotations

from .constants import BASE_FREQ, DEFAULT_PACE, DEFAULT_VOLUME
from .mapping import Mapper
from .parsers import Iterate, Termination, Tolerances
from .player import LivePerformer, Performer, WavPerformer
from .synth import Synth


class Sonifier:
    """Feed convergence measures in directly and hear them.

    Parameters
    ----------
    feas_tol, opt_tol
        The tolerances at which each measure counts as converged.
    wav
        Render into this WAV file instead of playing live.
    pace
        Least time each update sounds, in seconds. By default live playback has
        none: each update is heard as it comes, however fast they come. Set it
        to replay a stored history, which would otherwise go by in an instant.
        A WAV file has no clock but this one, so there it defaults to 0.01.
    voices
        Measures to play, such as ``{"feasibility"}``; ``None`` plays them all.
        ``{"clicks"}`` plays only the click on each update.
    volume, base_freq, ticks
        As for the command line.
    """

    def __init__(
        self,
        feas_tol: float = 1e-6,
        opt_tol: float = 1e-6,
        wav: str | None = None,
        pace: float | None = None,
        volume: float = DEFAULT_VOLUME,
        base_freq: float = BASE_FREQ,
        ticks: bool = True,
        voices: set[str] | None = None,
    ):
        self._tol = Tolerances(feas_tol, opt_tol)
        mapper = Mapper(base_freq=base_freq, voices=frozenset(voices) if voices else None)
        synth = Synth(volume=volume)
        if pace is None:
            pace = DEFAULT_PACE if wav else 0.0
        if wav:
            self.performer: Performer = WavPerformer(
                mapper, synth, pace=pace, ticks=ticks, path=wav
            )
        else:
            self.performer = LivePerformer(mapper, synth, pace=pace, ticks=ticks)
        self._k = 0

    def update(
        self,
        feasibility: float,
        optimality: float,
        complementarity: float | None = None,
        restoration: bool = False,
        quality: float | None = None,
    ) -> None:
        """Sound one iteration.

        ``quality`` rates it from 0 (stuck) to 1 (clean) and is heard in its
        click; :func:`~kktone.parsers.step_quality` works one out from a step
        length or a trial count.
        """
        self.performer.submit(
            Iterate(
                "api",
                self._k,
                feasibility=feasibility,
                optimality=optimality,
                complementarity=complementarity,
                restoration=restoration,
                quality=quality,
                tolerances=self._tol,
            )
        )
        self._k += 1

    def finish(self, success: bool, message: str = "") -> None:
        """Play the closing cadence."""
        self.performer.submit(Termination("api", success, message))

    def close(self) -> None:
        self.performer.close()

    def __enter__(self) -> Sonifier:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
