"""How convergence measures become sound.

The tone is a chord built on a base pitch, the chord's reference, which no
voice plays itself. Each voice stands for one convergence measure and sounds
a fixed interval from the base (see :data:`~kktone.constants.INTERVALS`):

* feasibility is an octave below it, a bass under the chord (1/2),
* optimality is the fifth above it (3/2),
* complementarity, for solvers that report it (Uno), is the major third (5/4).

A measure's *progress* runs from 0, at the largest value seen so far, to 1, at
its tolerance, on a log scale. A voice far from its tolerance is detuned from
its interval, so the chord beats and sours; it growls, with a fast deep
amplitude flutter; and it is bright, buzzy with harmonics. As the measure
falls, the voice slides into tune, the growl slows and fades, and the tone
softens toward a sine. Far from tolerance a voice also sways in pitch, like
whalesong, and it grows still as it converges. A voice is loud when its measure
changes and falls back when it doesn't. Each voice also climbs an octave with its
own progress, the way a Sidewinder's seeker tone climbs as it closes on a lock,
so the voices part when one measure lags and meet in the chord when all have
converged. The clicks climb with the least-converged measure.

When every measure is inside its tolerance the chord is in tune and an octave
voice joins it: the lock tone. A feasibility restoration phase colors the chord
minor. On termination the chord resolves (success) or droops and fades
(failure).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .constants import (
    BASE_FREQ,
    BRIGHT_FAR,
    BRIGHT_NEAR,
    CLICK_DECAY,
    CLICK_INTERVAL,
    COMPL,
    DETUNE,
    DETUNE_CENTS,
    FADE_OUT,
    FADE_OUT_GLIDE,
    FAILURE_BRIGHT,
    FAILURE_CLASH,
    FAILURE_FADE,
    FAILURE_FADE_GLIDE,
    FAILURE_GROWL_DEPTH,
    FAILURE_GROWL_RATE,
    FAILURE_RUMBLE,
    FAILURE_SAG,
    FAILURE_SAG_GLIDE,
    FAILURE_SEMITONES,
    FEAS,
    FULL_NEWS,
    GLIDE,
    GROWL_CURVE,
    GROWL_DEPTH,
    GROWL_RATE_FAR,
    GROWL_RATE_NEAR,
    INTERVALS,
    LEAST_NEWS,
    LOCK,
    N_VOICES,
    OPT,
    REST,
    RESTORATION_GROWL,
    RESTORATION_INTERVAL,
    RESTORATION_LEVEL,
    RISE_OCTAVES,
    RUMBLE_CURVE,
    RUMBLE_LEVEL,
    SUCCESS_BRIGHT,
    SUCCESS_FADE,
    SUCCESS_FADE_GLIDE,
    SUCCESS_GROWL_RATE,
    SUCCESS_LOCK_LEVEL,
    SUCCESS_RING,
    SUCCESS_RING_GLIDE,
    VOICE_LEVELS,
)
from .parsers import PARSERS, Iterate, Termination, Tolerances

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
    #: How much of its timbre's pitch sway each voice has, 0 to 1.
    sway: np.ndarray = field(default_factory=lambda: np.zeros(N_VOICES))
    #: How much each voice has to tell, 0 to 1. It lifts the voice's level, which
    #: then sinks with time constant ``rest``, in seconds: a voice whose measure
    #: isn't changing falls back rather than wearing on the listener.
    news: np.ndarray = field(default_factory=lambda: np.ones(N_VOICES))
    rest: float = math.inf
    noise: float = 0.0
    gain: float = 1.0
    #: Seconds the synth takes to reach these targets.
    glide: float = GLIDE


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
        How far each voice climbs between no progress and convergence of its
        own measure.
    detune_cents
        How far out of tune a voice is with no progress.
    feas_tol, opt_tol
        Tolerances that override the solver's own and the defaults.
    voices
        Measures to play, from :data:`VOICES`; ``None`` plays them all. With a
        subset, the clicks' pitch and the lock follow only those measures, so
        each can be heard on its own. ``{"clicks"}`` silences everything but the
        clicks, whose pitch then follows every measure.
    """

    base_freq: float = BASE_FREQ
    rise_octaves: float = RISE_OCTAVES
    detune_cents: float = DETUNE_CENTS
    feas_tol: float | None = None
    opt_tol: float | None = None
    voices: frozenset[str] | None = None

    def __post_init__(self):
        self.feas = Progress()
        self.opt = Progress()
        self.compl = Progress()
        self.last: Targets = Targets()
        #: Each voice's progress when it last had news, and whether in restoration.
        self._told = np.full(N_VOICES, -math.inf)
        self._restoring = False
        #: The clicks' base pitch now; it climbs with the least-converged measure.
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

        t = Targets(rest=REST)
        progress = np.zeros(N_VOICES)
        self.base = self._climbed(overall)

        def voice(slot, c, detune=None, level=None, interval=None):
            far = 1.0 - c
            detune = DETUNE[slot] if detune is None else detune
            cents = detune * self.detune_cents * far
            ratio = INTERVALS[slot] if interval is None else interval
            t.freq[slot] = self._climbed(c) * ratio * 2.0 ** (cents / 1200.0)
            t.amp[slot] = VOICE_LEVELS[slot] if level is None else level
            t.rough[slot] = GROWL_DEPTH * far**GROWL_CURVE
            t.am_rate[slot] = GROWL_RATE_NEAR + (GROWL_RATE_FAR - GROWL_RATE_NEAR) * far
            t.bright[slot] = BRIGHT_NEAR + (BRIGHT_FAR - BRIGHT_NEAR) * far
            t.sway[slot] = far
            progress[slot] = c

        voice(FEAS, c_f)
        voice(OPT, c_o)
        if c_c is not None:
            voice(COMPL, c_c)
        if it.restoration and self._plays("feasibility"):
            voice(COMPL, min(progresses), 0.0, RESTORATION_LEVEL, RESTORATION_INTERVAL)
            t.rough[COMPL] = max(t.rough[COMPL], RESTORATION_GROWL)
        if not self._plays("feasibility"):
            t.amp[FEAS] = 0.0
        if not self._plays("optimality"):
            t.amp[OPT] = 0.0
        if not (self._plays("complementarity") or (it.restoration and self._plays("feasibility"))):
            t.amp[COMPL] = 0.0
        if locked:
            voice(LOCK, 1.0)
        else:
            t.freq[LOCK] = self._climbed(1.0) * INTERVALS[LOCK]

        t.news = self._news(progress, it.restoration)

        # The growl's noise floor fades as the solution closes in.
        t.noise = RUMBLE_LEVEL * (1.0 - overall) ** RUMBLE_CURVE
        if self.clicks_only:
            t.amp[:] = 0.0
            t.noise = 0.0
            t.glide = 0.001  # so the first click isn't lost in a fade-in
        self.last = t
        return t

    def _climbed(self, progress: float) -> float:
        """The base pitch for a voice whose measure has made this much progress."""
        return self.base_freq * 2.0 ** (self.rise_octaves * progress)

    def _news(self, progress: np.ndarray, restoring: bool) -> np.ndarray:
        """How much each voice has to tell, given its progress now."""
        if restoring != self._restoring:
            self._told[:] = -math.inf  # a new phase is news for every voice
            self._restoring = restoring
        change = np.abs(progress - self._told)
        fresh = change >= LEAST_NEWS
        self._told[fresh] = progress[fresh]
        return np.where(fresh, np.minimum(change / FULL_NEWS, 1.0), 0.0)

    @property
    def clicks_only(self) -> bool:
        """Whether the clicks are all there is to hear."""
        return self.voices == {CLICKS}

    def _let_click_ring(self) -> list[tuple[Targets, float]]:
        """The ending when only clicks play: silence, once the last has died away."""
        silent = Targets(glide=0.001)
        return [(silent, 5 * CLICK_DECAY + 0.02), (Targets(gain=0.0, glide=0.01), 0.05)]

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
        """Pitch of the per-iteration blip."""
        return self.base * CLICK_INTERVAL

    def cadence(self, term: Termination) -> list[tuple[Targets, float]]:
        """Closing gestures as (targets, seconds to hold) pairs."""
        if self.clicks_only:
            return self._let_click_ring()
        if term.success:
            base = self._climbed(1.0)
            ring = Targets(glide=SUCCESS_RING_GLIDE)
            ring.freq[:] = [base * INTERVALS[slot] for slot in range(N_VOICES)]
            ring.amp[:] = [VOICE_LEVELS[slot] for slot in range(N_VOICES)]
            ring.amp[LOCK] = SUCCESS_LOCK_LEVEL
            ring.amp *= self._mask()
            ring.bright[:] = SUCCESS_BRIGHT
            ring.am_rate[:] = SUCCESS_GROWL_RATE
            fade = Targets(**{**ring.__dict__, "gain": 0.0, "glide": SUCCESS_FADE_GLIDE})
            return [(ring, SUCCESS_RING), (fade, SUCCESS_FADE)]
        sour = Targets(glide=FAILURE_SAG_GLIDE)
        last = self.last
        # Everything sags, but optimality lands on a clash with the base (as the
        # detuned feasibility voice last implied it).
        sour.freq[:] = last.freq * 2.0 ** (FAILURE_SEMITONES / 12.0)
        heard_base = last.freq[FEAS] / INTERVALS[FEAS]
        sour.freq[OPT] = heard_base * FAILURE_CLASH
        sour.amp[:] = (
            np.maximum(last.amp, [VOICE_LEVELS[FEAS], VOICE_LEVELS[OPT], 0.0, 0.0]) * self._mask()
        )
        sour.rough[:] = FAILURE_GROWL_DEPTH
        sour.am_rate[:] = FAILURE_GROWL_RATE
        sour.bright[:] = FAILURE_BRIGHT
        sour.noise = FAILURE_RUMBLE
        fade = Targets(**{**sour.__dict__, "gain": 0.0, "glide": FAILURE_FADE_GLIDE})
        return [(sour, FAILURE_SAG), (fade, FAILURE_FADE)]

    def quick_fade(self) -> Targets:
        """Silence fast, for playback cut short by Ctrl-C."""
        return Targets(
            **{**self.last.__dict__, "gain": 0.0, "glide": 0.05, "news": np.zeros(N_VOICES)}
        )

    def fade_out(self) -> list[tuple[Targets, float]]:
        """Fade whatever is playing, for a stream that ends without a termination message."""
        if self.clicks_only:
            return self._let_click_ring()
        t = Targets(
            **{
                **self.last.__dict__,
                "gain": 0.0,
                "glide": FADE_OUT_GLIDE,
                "news": np.zeros(N_VOICES),
            }
        )
        return [(t, FADE_OUT)]
