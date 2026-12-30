"""The constants that shape the sound, in one place to tune.

The code that uses them is in :mod:`~kktone.mapping`, :mod:`~kktone.synth` and
:mod:`~kktone.player`. "Far" and "near" below mean a measure with no progress
yet, and one at its tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Pitch ---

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
#: The base pitch before any progress, in Hz: a G.
BASE_FREQ = 196
#: How far each voice climbs from far to near, in octaves. Much more than one and
#: feasibility would climb past optimality.
RISE_OCTAVES = 1.0
#: How far out of tune a far voice is, in cents, and each voice's share of it.
#: Feasibility goes flat and optimality sharp, so they beat against each other.
DETUNE_CENTS = 80.0
DETUNE = {FEAS: -0.5, OPT: 1.0, COMPL: -1.0, LOCK: 0.0}
#: Seconds the sound takes to glide to each new iteration.
GLIDE = 0.08

# --- Loudness ---

#: Overall output level, 0 to 1, unless --volume is given.
DEFAULT_VOLUME = 0.5
#: Each voice's loudness, before the volume.
VOICE_LEVELS = {FEAS: 0.30, OPT: 0.24, COMPL: 0.16, LOCK: 0.18}
#: The loudness of restoration's minor third.
RESTORATION_LEVEL = 0.20

# --- Growl ---

#: Depth of a far voice's flutter, 0 to 1, and the curve it fades along: below
#: 1, the growl holds on until the measure is close to its tolerance.
GROWL_DEPTH = 0.9
GROWL_CURVE = 0.7
#: The flutter's speed, in Hz.
GROWL_RATE_FAR = 30.0
GROWL_RATE_NEAR = 7.0
#: The least depth of flutter on restoration's minor third.
RESTORATION_GROWL = 0.3
#: Loudness of the low rumble under a far chord, and the curve it fades along:
#: above 1, it is mostly gone early on.
RUMBLE_LEVEL = 0.035
RUMBLE_CURVE = 1.5
#: How bright, or buzzy, a voice is, 0 to 1.
BRIGHT_FAR = 0.85
BRIGHT_NEAR = 0.1

# --- Loudness of a voice whose measure isn't changing ---

#: How loud a voice with nothing new to say becomes, next to its full level.
RESTING_LEVEL = 0.25
#: Seconds for a voice with no news to fall most of the way to its resting level.
REST = 1.5
#: The change in a measure's progress that is news enough for full volume, about
#: half a factor of ten, and the least that counts as a change at all. Smaller
#: ones add up until they do.
FULL_NEWS = 0.05
LEAST_NEWS = 0.01

# --- The click on each iteration ---

#: Distortion of the dirtiest click; higher is buzzier.
CLICK_OVERDRIVE = 6.0
#: How far the dirtiest click's phase wanders, in radians; higher is grittier.
CLICK_ROUGHNESS = 0.9
#: A click's peak loudness, before the volume; compare VOICE_LEVELS.
CLICK_LEVEL = 0.07
#: A click's pitch as a multiple of the base pitch: two octaves above it.
CLICK_INTERVAL = 4.0
#: Seconds for a click to fade to about a third; higher rings longer. It is cut
#: off, all but silent, after five times this.
CLICK_DECAY = 0.012
#: Factors of ten a step can be cut by before its quality reaches 0.
QUALITY_DECADES = 4.0

# --- Endings ---

#: On success the chord rings in tune, then fades. Seconds for each, and the
#: time constants they move with.
SUCCESS_RING = 1.2
SUCCESS_RING_GLIDE = 0.12
SUCCESS_FADE = 1.8
SUCCESS_FADE_GLIDE = 1.4
#: The octave voice is a little louder in the closing chord than while running.
SUCCESS_LOCK_LEVEL = 0.20
SUCCESS_BRIGHT = 0.08
#: The flutter's speed as the last of the growl dies away, in Hz.
SUCCESS_GROWL_RATE = 5.0

#: On failure the chord sags and sours, then fades.
FAILURE_SAG = 1.0
FAILURE_SAG_GLIDE = 1.0
FAILURE_FADE = 1.2
FAILURE_FADE_GLIDE = 1.0
#: How far it sags, in semitones: a fifth.
FAILURE_SEMITONES = -7.0
#: Optimality's pitch as a multiple of the base: a flat tritone, to clash.
FAILURE_CLASH = 1.41 * 2.0 ** (-1 / 12)
FAILURE_GROWL_DEPTH = 0.9
FAILURE_GROWL_RATE = 4.0
FAILURE_BRIGHT = 0.6
FAILURE_RUMBLE = 0.04

#: Output that stops with no verdict just fades.
FADE_OUT = 0.8
FADE_OUT_GLIDE = 0.6

# --- Pace ---

#: Least seconds each iteration of a replay or a WAV file sounds.
DEFAULT_PACE = 0.01
#: Least seconds of iterations a demo plays when --pace is not given.
DEMO_SECONDS = 3.0

# --- Instruments ---


@dataclass(frozen=True)
class Timbre:
    """One voice's instrument: its partials and how it moves.

    ``ratios`` are the partials' frequencies as multiples of the voice's pitch
    and ``weights`` their loudness when fully bright. ``order`` ranks each
    partial for darkening: a partial of order n is scaled by ``g**n``, where
    ``g`` grows with the voice's ``bright`` target, so a dull voice keeps its
    lowest partials, and with them its character, while the upper ones fade.
    ``vibrato`` is a pitch sway's depth (a fraction of the pitch) at a ``sway``
    target of 1, and ``vibrato_rate`` its speed in Hz.
    """

    ratios: tuple[float, ...]
    weights: tuple[float, ...]
    order: tuple[float, ...]
    vibrato: float = 0.0
    vibrato_rate: float = 5.5


#: Feasibility is a whale's moan: low and rounded, swaying slowly.
MOAN = Timbre(
    ratios=(1, 2, 3, 5, 1, 1, 1),
    weights=(1.0, 0.55, 0.2, 0.1, 0.0, 0.0, 0.0),
    order=(0, 1, 2, 3, 0, 0, 0),
    vibrato=0.035,
    vibrato_rate=0.7,
)
#: Optimality is a whale's cry: higher and glassier, swaying faster.
CRY = Timbre(
    ratios=(1, 2, 5, 1, 1, 1, 1),
    weights=(1.0, 0.3, 0.18, 0.0, 0.0, 0.0, 0.0),
    order=(0, 1, 2, 0, 0, 0, 0),
    vibrato=0.042,
    vibrato_rate=1.3,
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
TIMBRES = {FEAS: MOAN, OPT: CRY, COMPL: BAR, LOCK: PURE}
