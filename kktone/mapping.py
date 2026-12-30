"""How convergence measures become sound.

The tone is a chord built on a base pitch, the chord's reference, which no
voice plays itself. Each voice stands for one convergence measure and sounds
a fixed interval from the base (see :data:`INTERVALS`):

* feasibility is an octave below it, a bass under the chord (1/2),
* optimality is the fifth above it (3/2),
* complementarity, for solvers that report it (Uno), is the major third (5/4).

A measure's *progress* runs from 0, at the largest value seen so far, to 1, at
its tolerance, on a log scale. A voice far from its tolerance is detuned from
its interval, so the chord beats and sours; it growls, with a fast deep
amplitude flutter; and it is bright, buzzy with harmonics. As the measure
falls, the voice slides into tune, the growl slows and fades, and the tone
softens toward a sine. The whole chord also rises by up to an octave with the
least-converged measure, the way a Sidewinder's seeker tone climbs as it
closes on a lock.

When every measure is inside its tolerance the chord is in tune and an octave
voice joins it: the lock tone. A feasibility restoration phase colors the chord
minor. On termination the chord resolves (success) or droops and fades
(failure).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .parsers import PARSERS, Iterate, Termination, Tolerances

#: Voice slots in the synth: feasibility, optimality, complementarity (which
#: also carries the minor color of restoration) and the lock tone.
N_VOICES = 4
FEAS, OPT, COMPL, LOCK = range(N_VOICES)

#: Each voice's pitch as a multiple of the base pitch. Exact ratios, not
#: equal-tempered semitones, so an in-tune chord is steady, without beats.
INTERVALS = {
    FEAS: 1 / 2,  # an octave below: the bass
    OPT: 3 / 2,  # a fifth above
    COMPL: 5 / 4,  # a major third above
    LOCK: 2,  # an octave above
}
#: The complementarity slot's pitch during feasibility restoration: a minor
#: third above the base, which turns the chord minor.
RESTORATION_INTERVAL = 6 / 5

#: The measures, which can be played alone or in any combination.
VOICES = ("feasibility", "optimality", "complementarity")
#: Asked for alone, plays the click on each iteration and nothing else. The
#: clicks sound with any other choice of voices too.
CLICKS = "clicks"
#: Names accepted for each measure, and for the clicks.
VOICE_ALIASES = {
    "feasibility": "feasibility",
    "feas": "feasibility",
    "primal": "feasibility",
    "optimality": "optimality",
    "opt": "optimality",
    "dual": "optimality",
    "stationarity": "optimality",
    "complementarity": "complementarity",
    "compl": "complementarity",
    "clicks": CLICKS,
    "ticks": CLICKS,
}


def parse_voices(text: str) -> frozenset[str]:
    """Turn ``"primal,dual"`` and the like into a set of measure names."""
    names = set()
    for word in text.split(","):
        word = word.strip().lower()
        if word not in VOICE_ALIASES:
            raise ValueError(
                f"unknown voice {word!r}; choose from {', '.join(sorted(VOICE_ALIASES))}"
            )
        names.add(VOICE_ALIASES[word])
    return frozenset(names)


@dataclass
class Targets:
    """What the synth should be playing; it glides toward these."""

    freq: np.ndarray = field(default_factory=lambda: np.full(N_VOICES, 220.0))
    amp: np.ndarray = field(default_factory=lambda: np.zeros(N_VOICES))
    rough: np.ndarray = field(default_factory=lambda: np.zeros(N_VOICES))
    am_rate: np.ndarray = field(default_factory=lambda: np.full(N_VOICES, 6.0))
    bright: np.ndarray = field(default_factory=lambda: np.zeros(N_VOICES))
    noise: float = 0.0
    gain: float = 1.0
    #: Seconds the synth takes to reach these targets.
    glide: float = 0.08


class Progress:
    """Tracks one convergence measure as progress from 0 (worst seen) to 1 (tolerance)."""

    def __init__(self, min_decades: float = 2.0):
        self.min_decades = min_decades
        self.worst: float | None = None

    def update(self, value: float | None, tol: float) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value):
            return 0.0
        value = abs(value)
        if value <= tol:
            return 1.0
        lv, lt = math.log10(value), math.log10(tol)
        if self.worst is None or lv > self.worst:
            self.worst = lv
        top = max(self.worst, lt + self.min_decades)
        return min(1.0, max(0.0, (top - lv) / (top - lt)))


@dataclass
class Mapper:
    """Turns solver events into synth :class:`Targets`.

    Parameters
    ----------
    base_freq
        The base pitch before any progress, in Hz: the chord's reference,
        which each voice sounds a fixed interval from (:data:`INTERVALS`).
    rise_octaves
        How far the chord climbs between no progress and convergence.
    detune_cents
        How far out of tune a voice is with no progress.
    feas_tol, opt_tol
        Tolerances that override the solver's own and the defaults.
    voices
        Measures to play, from :data:`VOICES`; ``None`` plays them all. With a
        subset, the climb in pitch and the lock follow only those measures,
        so each can be heard on its own. ``{"clicks"}`` silences everything but
        the clicks, whose pitch then follows every measure.
    """

    base_freq: float = 196.0
    rise_octaves: float = 1.0
    detune_cents: float = 80.0
    feas_tol: float | None = None
    opt_tol: float | None = None
    voices: frozenset[str] | None = None

    def __post_init__(self):
        self.feas = Progress()
        self.opt = Progress()
        self.compl = Progress()
        self.last: Targets = Targets()
        #: The base pitch now; it climbs with progress.
        self.base = self.base_freq

    def _tolerances(self, it: Iterate) -> Tolerances:
        default = PARSERS[it.solver].default_tolerances if it.solver in PARSERS else Tolerances()
        seen = it.tolerances or Tolerances()
        feas = self.feas_tol or seen.feasibility or default.feasibility or 1e-6
        opt = self.opt_tol or seen.optimality or default.optimality or 1e-6
        return Tolerances(feas, opt)

    def iterate(self, it: Iterate) -> Targets:
        tol = self._tolerances(it)
        c_f = self.feas.update(it.feasibility, tol.feasibility)
        c_o = self.opt.update(it.optimality, tol.optimality)
        c_c = self.compl.update(it.complementarity, tol.optimality)
        progresses = [c for c in (c_f, c_o, c_c) if c is not None]
        heard = [
            c
            for name, c in zip(VOICES, (c_f, c_o, c_c), strict=True)
            if c is not None and self._plays(name)
        ]
        # If the solver doesn't report any measure that was asked for, follow them all.
        overall = min(heard or progresses)
        locked = overall >= 1.0

        t = Targets()
        self.base = self.base_freq * 2.0 ** (self.rise_octaves * overall)

        def voice(slot, c, sign, amp, interval=None):
            far = 1.0 - c
            cents = sign * self.detune_cents * far
            ratio = INTERVALS[slot] if interval is None else interval
            t.freq[slot] = self.base * ratio * 2.0 ** (cents / 1200.0)
            t.amp[slot] = amp
            t.rough[slot] = 0.9 * far**0.7
            t.am_rate[slot] = 7.0 + 23.0 * far
            t.bright[slot] = 0.1 + 0.75 * far

        # Feasibility detunes flat and optimality sharp, so they beat against each other.
        voice(FEAS, c_f, -0.5, 0.30)
        voice(OPT, c_o, +1.0, 0.24)
        if c_c is not None:
            voice(COMPL, c_c, -1.0, 0.16)
        if it.restoration and self._plays("feasibility"):
            voice(COMPL, min(progresses), 0.0, 0.20, interval=RESTORATION_INTERVAL)
            t.rough[COMPL] = max(t.rough[COMPL], 0.3)
        if not self._plays("feasibility"):
            t.amp[FEAS] = 0.0
        if not self._plays("optimality"):
            t.amp[OPT] = 0.0
        if not (self._plays("complementarity") or (it.restoration and self._plays("feasibility"))):
            t.amp[COMPL] = 0.0
        if locked:
            voice(LOCK, 1.0, 0.0, 0.18)
        else:
            t.freq[LOCK] = self.base * INTERVALS[LOCK]

        # The growl's noise floor fades as the solution closes in.
        t.noise = 0.035 * (1.0 - overall) ** 1.5
        if self.clicks_only:
            t.amp[:] = 0.0
            t.noise = 0.0
            t.glide = 0.001  # so the first click isn't lost in a fade-in
        self.last = t
        return t

    @property
    def clicks_only(self) -> bool:
        """Whether the clicks are all there is to hear."""
        return self.voices == {CLICKS}

    def _let_click_ring(self) -> list[tuple[Targets, float]]:
        """The ending when only clicks play: silence, once the last has died away."""
        silent = Targets(glide=0.001)
        return [(silent, 0.08), (Targets(gain=0.0, glide=0.01), 0.05)]

    def _plays(self, name: str) -> bool:
        return self.voices is None or name in self.voices

    def _mask(self) -> np.ndarray:
        """Per-slot 1 or 0: which voices sound in the closing cadence."""
        return np.array(
            [
                self._plays("feasibility"),
                self._plays("optimality"),
                self._plays("complementarity"),
                True,
            ],
            float,
        )

    def tick_freq(self) -> float:
        """Pitch of the per-iteration blip: two octaves above the current base."""
        return self.base * 4.0

    def cadence(self, term: Termination) -> list[tuple[Targets, float]]:
        """Closing gestures as (targets, seconds to hold) pairs."""
        if self.clicks_only:
            return self._let_click_ring()
        if term.success:
            base = self.base_freq * 2.0**self.rise_octaves
            ring = Targets(glide=0.12)
            ring.freq[:] = [base * INTERVALS[slot] for slot in range(N_VOICES)]
            ring.amp[:] = np.array([0.30, 0.24, 0.16, 0.20]) * self._mask()
            ring.bright[:] = 0.08
            ring.am_rate[:] = 5.0
            fade = Targets(**{**ring.__dict__, "gain": 0.0, "glide": 1.4})
            return [(ring, 1.2), (fade, 1.8)]
        sour = Targets(glide=1.0)
        last = self.last
        # Everything sags a fifth, but optimality lands a flat tritone above the
        # base (as the detuned feasibility voice last implied it), clashing.
        sour.freq[:] = last.freq * 2.0 ** (-7.0 / 12.0)
        heard_base = last.freq[FEAS] / INTERVALS[FEAS]
        sour.freq[OPT] = heard_base * 2.0 ** (-1.0 / 12.0) * 1.41
        sour.amp[:] = np.maximum(last.amp, [0.3, 0.24, 0.0, 0.0]) * self._mask()
        sour.rough[:] = 0.9
        sour.am_rate[:] = 4.0
        sour.bright[:] = 0.6
        sour.noise = 0.04
        fade = Targets(**{**sour.__dict__, "gain": 0.0, "glide": 1.0})
        return [(sour, 1.0), (fade, 1.2)]

    def quick_fade(self) -> Targets:
        """Silence fast, for playback cut short by Ctrl-C."""
        return Targets(**{**self.last.__dict__, "gain": 0.0, "glide": 0.05})

    def fade_out(self) -> list[tuple[Targets, float]]:
        """Fade whatever is playing, for a stream that ends without a termination message."""
        if self.clicks_only:
            return self._let_click_ring()
        t = Targets(**{**self.last.__dict__, "gain": 0.0, "glide": 0.6})
        return [(t, 0.8)]
