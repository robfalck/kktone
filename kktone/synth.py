"""A small additive synthesizer that glides toward :class:`~kktone.mapping.Targets`.

It renders mono float32 blocks on demand, so the same engine feeds a live
audio callback and an offline WAV render.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from .mapping import COMPL, FEAS, LOCK, N_VOICES, OPT, Targets

TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class Timbre:
    """One voice's instrument: its partials and how it moves.

    ``ratios`` are the partials' frequencies as multiples of the voice's pitch
    and ``weights`` their loudness when fully bright. ``order`` ranks each
    partial for darkening: a partial of order n is scaled by ``g**n``, where
    ``g`` grows with the voice's ``bright`` target, so a dull voice keeps its
    lowest partials, and with them its character, while the upper ones fade.
    ``vibrato`` is a pitch wobble's depth (a fraction of the pitch) and
    ``vibrato_rate`` its speed in Hz.
    """

    ratios: tuple[float, ...]
    weights: tuple[float, ...]
    order: tuple[float, ...]
    vibrato: float = 0.0
    vibrato_rate: float = 5.5


#: Feasibility is a reed: odd harmonics, hollow like a clarinet's low register.
REED = Timbre(
    ratios=(1, 2, 3, 4, 5, 6, 7),
    weights=(1.0, 0.04, 0.75, 0.03, 0.5, 0.02, 0.3),
    order=(0, 1, 1, 2, 2, 3, 3),
)
#: Optimality is a bowed string: every harmonic, strong up high, with vibrato.
STRING = Timbre(
    ratios=(1, 2, 3, 4, 5, 6, 7),
    weights=(1.0, 0.8, 0.6, 0.5, 0.4, 0.33, 0.28),
    order=(0, 1, 2, 3, 4, 5, 6),
    vibrato=0.006,
    vibrato_rate=5.5,
)
#: Complementarity (and restoration's minor third) is a mallet bar, tuned like
#: a vibraphone's to partials at 1, 4 and 10 times its pitch: glassy, bell-like.
BAR = Timbre(
    ratios=(1, 4, 10, 1, 1, 1, 1),
    weights=(1.0, 0.45, 0.2, 0.0, 0.0, 0.0, 0.0),
    order=(0, 1, 2, 0, 0, 0, 0),
)
#: The lock tone stays nearly a sine, the seeker's clean tone.
PURE = Timbre(
    ratios=(1, 2, 3, 4, 5, 6, 7),
    weights=(1.0, 0.12, 0.03, 0.0, 0.0, 0.0, 0.0),
    order=(0, 1, 2, 0, 0, 0, 0),
)

#: The instrument in each voice slot.
TIMBRES = {FEAS: REED, OPT: STRING, COMPL: BAR, LOCK: PURE}


class Synth:
    """Additive synth: four voices, amplitude-modulation growl, noise, and ticks.

    Each voice has its own :class:`Timbre`, so the measures can be told apart
    by ear, not only by pitch.

    Parameters
    ----------
    sample_rate
        Samples per second.
    volume
        Overall output level, 0 to 1.
    timbres
        The instrument in each voice slot; :data:`TIMBRES` by default.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        volume: float = 0.5,
        timbres: dict[int, Timbre] | None = None,
    ):
        self.sr = sample_rate
        self.volume = volume
        timbres = {**TIMBRES, **(timbres or {})}
        slots = [timbres[v] for v in range(N_VOICES)]
        # Partial tables, shape (partials, voices, 1), to broadcast over samples.
        self.ratio = np.array([s.ratios for s in slots], float).T[:, :, None]
        self.weight = np.array([s.weights for s in slots], float).T[:, :, None]
        self.order = np.array([s.order for s in slots], float).T[:, :, None]
        self.vib_depth = np.array([s.vibrato for s in slots], float)[:, None]
        self.vib_rate = np.array([s.vibrato_rate for s in slots], float)[:, None]
        self._lock = threading.Lock()
        self.target = Targets(gain=0.0)
        self._cur = self._params(Targets(gain=0.0))
        # One phase per partial, since inharmonic partials can't share a wrapped phase.
        self.phase = np.zeros(self.ratio.shape[:2])
        self.vib_phase = np.zeros(N_VOICES)
        self.am_phase = np.zeros(N_VOICES)
        self._noise_state = 0.0
        self._ticks: list[list] = []  # [waveform, samples elapsed]
        # A tick has decayed to silence (e**-5) after 0.06 s.
        self._tick_t = np.arange(int(0.06 * sample_rate)) / sample_rate
        # The dirt in a poor iteration's tick: a wandering phase, noise smoothed to
        # stay near the tick's pitch rather than hiss. It is the same every time,
        # so ticks differ only by how much of it they have.
        width = max(1, sample_rate // 1200)
        white = np.random.default_rng(0).standard_normal(len(self._tick_t) + width - 1)
        grit = np.convolve(white, np.ones(width) / math.sqrt(width), "valid")
        self._grit = grit - grit[0]
        self._rng = np.random.default_rng(0)

    @staticmethod
    def _params(t: Targets) -> dict[str, np.ndarray]:
        return {
            "freq": np.array(t.freq, float),
            "amp": np.array(t.amp, float),
            "rough": np.array(t.rough, float),
            "am_rate": np.array(t.am_rate, float),
            "bright": np.array(t.bright, float),
            "noise": np.array([t.noise], float),
            "gain": np.array([t.gain], float),
        }

    def set_targets(self, targets: Targets) -> None:
        with self._lock:
            self.target = targets

    def tick(self, freq: float, quality: float | None = None) -> None:
        """Queue a short blip, like the comparisons in a sorting visualization.

        It is always the same drop of sound at ``freq``, and ``quality`` only sets
        how dirty it is: 1, or ``None`` for unknown, is a clean sine, and toward 0
        it is overdriven and its phase wanders. Values outside 0 to 1 are clamped,
        and NaN counts as unknown.

        Blips queued within one block would start on the same sample and pile up
        into a loud click, so only the latest is kept.
        """
        OVERDRIVE = 6.0  # distortion of the dirtiest tick; higher is buzzier
        ROUGHNESS = 0.9  # how far the dirtiest tick's phase wanders, in radians; higher is grittier
        LEVEL = 0.07  # peak loudness, before the volume; the voices are 0.16 to 0.30
        DECAY = 0.012  # seconds to fade to about a third; _tick_t cuts the tick off at 5 times this
        if quality is None or math.isnan(quality):
            quality = 1.0
        dirt = 1.0 - min(1.0, max(0.0, quality))
        wave = np.sin(TWO_PI * freq * self._tick_t + ROUGHNESS * dirt * self._grit)
        if dirt > 0.0:
            drive = OVERDRIVE * dirt
            wave = np.tanh(drive * wave) / math.tanh(drive)
        wave *= LEVEL * np.exp(-self._tick_t / DECAY)
        with self._lock:
            self._ticks = [t for t in self._ticks if t[1] > 0]
            self._ticks.append([wave, 0])

    def render(self, n: int) -> np.ndarray:
        """Render the next ``n`` samples."""
        with self._lock:
            target = self.target
            self._ticks = [t for t in self._ticks if t[1] < len(t[0])]
            ticks = [tuple(t) for t in self._ticks]
            for tk in self._ticks:
                tk[1] += n
        goal = self._params(target)
        alpha = 1.0 - math.exp(-n / max(target.glide * self.sr, 1.0))
        prev = self._cur
        cur = {k: prev[k] + alpha * (goal[k] - prev[k]) for k in prev}
        self._cur = cur
        # Pitch glides geometrically so slides sound even across octaves.
        cur["freq"] = prev["freq"] * (goal["freq"] / prev["freq"]) ** alpha
        # Gain moves on a straight line, a full swing per glide time, so a fade
        # reaches silence instead of only approaching it.
        step = n / max(target.glide * self.sr, 1.0)
        cur["gain"] = prev["gain"] + np.clip(goal["gain"] - prev["gain"], -step, step)

        ramp = (np.arange(1, n + 1) / n)[None, :]

        def interp(key):
            return prev[key][:, None] + (cur[key] - prev[key])[:, None] * ramp

        freq = interp("freq")
        amp = interp("amp")
        rough = interp("rough")
        bright = interp("bright")
        am_rate = interp("am_rate")

        steps = np.arange(1, n + 1)[None, :]
        vib_phase = self.vib_phase[:, None] + TWO_PI * self.vib_rate * steps / self.sr
        self.vib_phase = vib_phase[:, -1] % TWO_PI
        freq = freq * (1.0 + self.vib_depth * np.sin(vib_phase))

        inc = TWO_PI * np.cumsum(self.ratio * freq[None, :, :], axis=2) / self.sr
        phase = self.phase[:, :, None] + inc
        self.phase = phase[:, :, -1] % TWO_PI
        am_phase = self.am_phase[:, None] + TWO_PI * np.cumsum(am_rate, axis=1) / self.sr
        self.am_phase = am_phase[:, -1] % TWO_PI

        # Upper partials fade as the voice dulls; normalized so brightness does
        # not change loudness.
        g = 0.45 + 0.5 * bright[None, :, :]
        weights = self.weight * g**self.order
        wave = (weights * np.sin(phase)).sum(axis=0) / weights.sum(axis=0)
        growl = 1.0 - rough * (0.5 + 0.5 * np.sin(am_phase))
        out = (amp * growl * wave).sum(axis=0)

        noise_level = interp("noise")[0]
        if noise_level.max() > 1e-5:
            white = self._rng.standard_normal(n)
            # One-pole low-pass gives the noise a rumble instead of a hiss.
            noise = np.empty(n)
            state, a = self._noise_state, 0.08
            for i in range(n):
                state += a * (white[i] - state)
                noise[i] = state
            self._noise_state = state
            out += noise_level * noise * 4.0 * (1.0 - 0.5 * rough[FEAS])

        for tick, elapsed in ticks:
            part = tick[elapsed : elapsed + n]
            out[: len(part)] += part

        # Squaring the linear ramp makes the fade sound even to the ear.
        out *= interp("gain")[0] ** 2 * self.volume
        return np.tanh(out).astype(np.float32)
