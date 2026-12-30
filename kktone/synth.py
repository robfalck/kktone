"""A small additive synthesizer that glides toward :class:`~kktone.mapping.Targets`.

It renders mono float32 blocks on demand, so the same engine feeds a live
audio callback and an offline WAV render.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .constants import (
    CLICK_DECAY,
    CLICK_LEVEL,
    CLICK_OVERDRIVE,
    CLICK_ROUGHNESS,
    DEFAULT_VOLUME,
    FEAS,
    N_VOICES,
    RESTING_LEVEL,
    TIMBRES,
    Timbre,
)
from .mapping import Targets

TWO_PI = 2.0 * math.pi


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
        volume: float = DEFAULT_VOLUME,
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
        # Each voice's level: raised by news, then sinking to RESTING_LEVEL.
        self._level = np.full(N_VOICES, RESTING_LEVEL)
        # One phase per partial, since inharmonic partials can't share a wrapped phase.
        self.phase = np.zeros(self.ratio.shape[:2])
        self.vib_phase = np.zeros(N_VOICES)
        self.am_phase = np.zeros(N_VOICES)
        self._noise_state = 0.0
        self._ticks: list[list] = []  # [waveform, samples elapsed]
        # A tick has all but decayed to silence (e**-5) after five decay times.
        self._tick_t = np.arange(round(5 * CLICK_DECAY * sample_rate)) / sample_rate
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
            "sway": np.array(t.sway, float),
            "noise": np.array([t.noise], float),
            "gain": np.array([t.gain], float),
        }

    def set_targets(self, targets: Targets) -> None:
        with self._lock:
            self.target = targets
            level = RESTING_LEVEL + (1.0 - RESTING_LEVEL) * targets.news
            self._level = np.maximum(self._level, level)

    def tick(self, freq: float, quality: float | None = None) -> None:
        """Queue a short blip, like the comparisons in a sorting visualization.

        It is always the same drop of sound at ``freq``, and ``quality`` only sets
        how dirty it is: 1, or ``None`` for unknown, is a clean sine, and toward 0
        it is overdriven and its phase wanders. Values outside 0 to 1 are clamped,
        and NaN counts as unknown.

        Blips queued within one block would start on the same sample and pile up
        into a loud click, so only the latest is kept.
        """
        if quality is None or math.isnan(quality):
            quality = 1.0
        dirt = 1.0 - min(1.0, max(0.0, quality))
        wave = np.sin(TWO_PI * freq * self._tick_t + CLICK_ROUGHNESS * dirt * self._grit)
        if dirt > 0.0:
            drive = CLICK_OVERDRIVE * dirt
            wave = np.tanh(drive * wave) / math.tanh(drive)
        wave *= CLICK_LEVEL * np.exp(-self._tick_t / CLICK_DECAY)
        with self._lock:
            self._ticks = [t for t in self._ticks if t[1] > 0]
            self._ticks.append([wave, 0])

    def render(self, n: int) -> np.ndarray:
        """Render the next ``n`` samples."""
        with self._lock:
            target = self.target
            level = self._level
            sink = math.exp(-n / (target.rest * self.sr))
            self._level = RESTING_LEVEL + (level - RESTING_LEVEL) * sink
            self._ticks = [t for t in self._ticks if t[1] < len(t[0])]
            ticks = [tuple(t) for t in self._ticks]
            for tk in self._ticks:
                tk[1] += n
        goal = self._params(target)
        goal["amp"] *= level
        goal["noise"] *= level.max()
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
        freq = freq * (1.0 + self.vib_depth * interp("sway") * np.sin(vib_phase))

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
