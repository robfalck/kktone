"""A small additive synthesizer that glides toward :class:`~kktone.mapping.Targets`.

It renders mono float32 blocks on demand, so the same engine feeds a live
audio callback and an offline WAV render.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .mapping import N_VOICES, ROOT, Targets

TWO_PI = 2.0 * math.pi


class Synth:
    """Additive synth: four voices, amplitude-modulation growl, noise, and ticks.

    Parameters
    ----------
    sample_rate
        Samples per second.
    volume
        Overall output level, 0 to 1.
    harmonics
        Partials per voice; ``bright`` sets how strongly the upper ones sound.
    """

    def __init__(self, sample_rate: int = 44100, volume: float = 0.5, harmonics: int = 7):
        self.sr = sample_rate
        self.volume = volume
        self.k = np.arange(1, harmonics + 1, dtype=float)[:, None, None]
        self._lock = threading.Lock()
        self.target = Targets(gain=0.0)
        self._cur = self._params(Targets(gain=0.0))
        self.phase = np.zeros(N_VOICES)
        self.am_phase = np.zeros(N_VOICES)
        self._noise_state = 0.0
        self._ticks: list[list[float]] = []  # [freq, samples elapsed]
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

    def tick(self, freq: float) -> None:
        """Queue a short blip, like the comparisons in a sorting visualization."""
        with self._lock:
            self._ticks.append([freq, 0.0])

    def render(self, n: int) -> np.ndarray:
        """Render the next ``n`` samples."""
        with self._lock:
            target = self.target
            # A tick has decayed to silence (e**-5) after 0.06 s.
            self._ticks = [t for t in self._ticks if t[1] < 0.06 * self.sr]
            ticks = list(self._ticks)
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

        phase = self.phase[:, None] + TWO_PI * np.cumsum(freq, axis=1) / self.sr
        self.phase = phase[:, -1] % TWO_PI
        am_phase = self.am_phase[:, None] + TWO_PI * np.cumsum(am_rate, axis=1) / self.sr
        self.am_phase = am_phase[:, -1] % TWO_PI

        # Partial k weighs bright**(k-1)/k; normalized so brightness does not change loudness.
        weights = bright[None, :, :] ** (self.k - 1.0) / self.k
        wave = (weights * np.sin(self.k * phase[None, :, :])).sum(axis=0) / weights.sum(axis=0)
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
            out += noise_level * noise * 4.0 * (1.0 - 0.5 * rough[ROOT])

        t = np.arange(n) / self.sr
        for tk in ticks:
            t0 = tk[1] / self.sr
            env = np.exp(-(t + t0) / 0.012)
            out += 0.07 * env * np.sin(TWO_PI * tk[0] * (t + t0))
            tk[1] += n

        # Squaring the linear ramp makes the fade sound even to the ear.
        out *= interp("gain")[0] ** 2 * self.volume
        return np.tanh(out).astype(np.float32)
