import wave

import numpy as np
import pytest

from kktone.cli import main
from kktone.constants import COMPL, FEAS, INTERVALS, LOCK, OPT
from kktone.mapping import Mapper, Targets
from kktone.parsers import Iterate, Termination, Tolerances
from kktone.synth import Synth


def it(feas, opt, **kw):
    return Iterate("ipopt", 0, feas, opt, tolerances=Tolerances(1e-6, 1e-6), **kw)


def test_chord_comes_into_tune_and_locks():
    m = Mapper()
    far = m.iterate(it(1.0, 1.0))
    ratio_far = far.freq[OPT] / far.freq[FEAS]
    assert abs(ratio_far - INTERVALS[OPT] / INTERVALS[FEAS]) > 0.06
    assert far.rough[FEAS] > 0.5 and far.amp[LOCK] == 0

    near = m.iterate(it(1e-7, 1e-7))
    assert np.isclose(near.freq[OPT] / near.freq[FEAS], INTERVALS[OPT] / INTERVALS[FEAS])
    assert near.rough.max() == 0 and near.amp[LOCK] > 0
    assert near.freq[FEAS] > far.freq[FEAS]  # the Sidewinder climb


def test_lagging_measure_is_the_detuned_one():
    m = Mapper()
    m.iterate(it(1.0, 1.0))
    t = m.iterate(it(1e-7, 1e-2))
    assert t.rough[FEAS] == 0 and t.rough[OPT] > 0


def test_each_voice_climbs_with_its_own_measure():
    m = Mapper()
    start = m.iterate(it(1.0, 1.0))
    click = m.tick_freq()
    t = m.iterate(it(1e-7, 1.0))  # feasible, with optimality no better
    assert t.freq[FEAS] > 1.9 * start.freq[FEAS]
    assert t.freq[OPT] == start.freq[OPT]
    assert m.tick_freq() == click  # the clicks follow the laggard
    assert t.freq[FEAS] < t.freq[OPT]  # even so, they don't cross
    done = m.iterate(it(1e-7, 1e-7))
    ring = m.cadence(Termination("ipopt", True, ""))[0][0]
    assert np.allclose(done.freq[[FEAS, OPT, LOCK]], ring.freq[[FEAS, OPT, LOCK]])


def test_cadence_ends_silent():
    m = Mapper()
    m.iterate(it(1.0, 1.0))
    for success in (True, False):
        gestures = m.cadence(Termination("ipopt", success, ""))
        assert gestures[-1][0].gain == 0


def test_synth_renders_bounded_finite_audio():
    s = Synth()
    m = Mapper()
    s.set_targets(m.iterate(it(1.0, 1.0)))
    s.tick(800.0)
    out = np.concatenate([s.render(512) for _ in range(40)])
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert 0.01 < np.abs(out).max() <= 1.0


def test_demo_renders_wav(tmp_path, capsys):
    path = tmp_path / "uno.wav"
    assert main(["demo", "uno", "--wav", str(path)]) == 0
    with wave.open(str(path)) as w:
        seconds = w.getnframes() / w.getframerate()
    # 44 iterations stretched to 3 s, plus the closing cadence.
    assert 3.0 < seconds < 3.0 + 4.0


def test_run_passes_through_the_commands_exit_status(tmp_path):
    import sys
    from importlib import resources

    log = resources.files("kktone.samples").joinpath("ipopt.log")
    script = tmp_path / "solver.py"
    script.write_text(f"import sys\nsys.stdout.write(open({str(log)!r}).read())\nsys.exit(3)\n")
    wav = tmp_path / "run.wav"
    args = ["run", "--wav", str(wav), "--pace", "0.001", "--", sys.executable, str(script)]
    assert main(args) == 3
    assert wav.exists()


def test_run_reports_a_missing_command(tmp_path, capsys):
    wav = tmp_path / "run.wav"
    assert main(["run", "--wav", str(wav), "--", "no-such-solver-kktone"]) == 127
    assert "command not found" in capsys.readouterr().err


def test_follow_stops_at_termination(tmp_path):
    from importlib import resources

    log = tmp_path / "snopt.out"
    log.write_text(resources.files("kktone.samples").joinpath("snopt.log").read_text())
    wav = tmp_path / "follow.wav"
    assert main(["--follow", str(log), "--wav", str(wav), "--pace", "0.001"]) == 0


def test_failure_exit_status(tmp_path):
    log = tmp_path / "fail.out"
    log.write_text(
        "iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls\n"
        "   0  1.0e+00 1.00e+00 1.00e+00   0.0 0.00e+00    -  0.00e+00 0.00e+00   0\n"
        "EXIT: Maximum Number of Iterations Exceeded.\n"
    )
    assert main([str(log), "--wav", str(tmp_path / "f.wav")]) == 1


class _FakeStream:
    """Stands in for sounddevice.RawOutputStream, so live playback runs without audio."""

    def __init__(self, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


def test_ctrl_c_cuts_live_playback_short(monkeypatch):
    import _thread
    import threading
    import time
    import types

    monkeypatch.setitem(
        __import__("sys").modules, "sounddevice", types.SimpleNamespace(RawOutputStream=_FakeStream)
    )
    # 530 iterations at a 1 s pace would queue almost nine minutes of playback.
    threading.Timer(0.5, _thread.interrupt_main).start()
    t0 = time.perf_counter()
    assert main(["demo", "ipopt", "--pace", "1.0"]) == 130
    assert time.perf_counter() - t0 < 3.0


@pytest.fixture
def fake_audio(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(
        sys.modules, "sounddevice", types.SimpleNamespace(RawOutputStream=_FakeStream)
    )


def test_audio_callback_fills_the_raw_buffer(fake_audio):
    from kktone.player import LivePerformer

    p = LivePerformer(Mapper(), Synth(), pace=0.0)
    p.synth.set_targets(Mapper().iterate(it(1.0, 1.0)))
    out = bytearray(4 * 512)  # float32, mono
    for _ in range(20):
        p._callback(memoryview(out), 512, None, None)
    assert np.abs(np.frombuffer(out, np.float32)).max() > 0.01
    p.close()


def test_running_solver_is_never_paced(tmp_path, fake_audio):
    import sys
    import time
    from importlib import resources

    log = resources.files("kktone.samples").joinpath("ipopt.log")
    script = tmp_path / "solver.py"
    script.write_text(f"import sys\nsys.stdout.write(open({str(log)!r}).read())\n")
    t0 = time.perf_counter()
    # Paced, these 530 iterations would take almost nine minutes.
    assert main(["run", "--pace", "1.0", "--", sys.executable, str(script)]) == 0
    assert time.perf_counter() - t0 < 10.0  # startup and the 3 s closing chord


def test_live_updates_are_heard_at_once(fake_audio):
    import time

    from kktone import Sonifier

    with Sonifier() as tone:
        for k in range(500):
            tone.update(feasibility=1.0, optimality=10.0 ** (-k / 100))
        tone.update(feasibility=1e-7, optimality=1e-7)
        deadline = time.perf_counter() + 2.0
        while tone.performer.iterations < 501 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert tone.performer.iterations == 501
        assert tone.performer.synth.target.amp[LOCK] > 0  # playing the newest update


def test_redirected_file_is_a_replay_but_a_pipe_is_live(tmp_path):
    import io
    import os

    from kktone.cli import _is_regular_file

    log = tmp_path / "run.out"
    log.write_text(IPOPT_LOG)
    with open(log) as f:
        assert _is_regular_file(f)
    r, w = os.pipe()
    os.close(w)
    with open(r) as f:
        assert not _is_regular_file(f)
    assert not _is_regular_file(io.StringIO())


def test_a_burst_of_ticks_is_no_louder_than_one():
    one, burst = Synth(), Synth()
    for s, n in ((one, 1), (burst, 100)):
        s.set_targets(Mapper().iterate(it(1.0, 1.0)))
        for _ in range(n):
            s.tick(800.0)
    assert np.array_equal(one.render(512), burst.render(512))


def test_quality_dirties_one_and_the_same_tick():
    def spectrum(quality, freq=800.0):
        s = Synth()
        s.set_targets(Targets(gain=1.0))  # silent voices, full gain
        for _ in range(20):
            s.render(512)
        s.tick(freq, quality)
        out = np.concatenate([s.render(512) for _ in range(6)])
        spec = np.abs(np.fft.rfft(out)) ** 2
        return np.fft.rfftfreq(len(out), 1 / s.sr), spec / spec.sum()

    def dirt(quality):  # share of the energy away from the tick's own pitch
        f, spec = spectrum(quality)
        return spec[np.abs(f - 800.0) > 200.0].sum()

    assert dirt(None) == dirt(1.0)
    assert dirt(1.0) < dirt(0.7) < dirt(0.4) < dirt(0.0)
    for quality in (1.0, 0.7, 0.4, 0.0):
        for freq in (800.0, 1600.0):
            f, spec = spectrum(quality, freq)
            # The pitch stays put, and stays the strongest part: no separate hiss.
            assert abs(f[spec.argmax()] - freq) < 0.05 * freq
            assert spec[f > 8 * freq].sum() < 0.1


@pytest.mark.parametrize(
    "quality, same_as",
    [(-50.0, 0.0), (3.0, 1.0), (float("nan"), 1.0), (float("-inf"), 0.0), (float("inf"), 1.0)],
)
def test_out_of_range_quality_is_clamped(quality, same_as):
    def render(q):
        s = Synth()
        s.set_targets(Targets(gain=1.0))
        s.tick(800.0, q)
        return np.concatenate([s.render(512) for _ in range(5)])

    assert np.array_equal(render(quality), render(same_as))


def test_only_clicks_silences_everything_else(tmp_path):
    from kktone.mapping import parse_voices

    m = Mapper(voices=parse_voices("clicks"))
    far = m.iterate(it(1.0, 1.0, restoration=True))
    far_pitch = m.tick_freq()
    near = m.iterate(it(1e-7, 1e-7))  # would lock
    for t in (far, near):
        assert t.amp.max() == 0 and t.noise == 0 and t.gain == 1
    assert m.tick_freq() > far_pitch  # the clicks still climb
    for success in (True, False):
        assert all(t.amp.max() == 0 for t, _ in m.cadence(Termination("ipopt", success, "")))

    log, wav = tmp_path / "run.out", tmp_path / "run.wav"
    log.write_text(IPOPT_LOG + "EXIT: Optimal Solution Found.\n")
    main([str(log), "--only", "clicks", "--pace", "0.2", "--wav", str(wav)])
    with wave.open(str(wav)) as w:
        a = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int))
    sr = 44100
    clicks = [a[int(s * sr) : int((s + 0.05) * sr)].max() for s in (0.0, 0.2)]
    assert min(clicks) > 300  # the first one included
    assert a[int(0.12 * sr) : int(0.19 * sr)].max() == 0  # silent between them
    assert a[-int(0.05 * sr) :].max() == 0


def test_only_clicks_adds_nothing_to_other_voices():
    from kktone.mapping import parse_voices

    a = Mapper(voices=parse_voices("primal")).iterate(it(1.0, 1.0))
    b = Mapper(voices=parse_voices("primal,clicks")).iterate(it(1.0, 1.0))
    assert np.array_equal(a.amp, b.amp) and a.noise == b.noise


def test_only_clicks_without_ticks_is_an_error(capsys):
    with pytest.raises(SystemExit):
        main(["demo", "uno", "--only", "clicks", "--no-ticks"])
    assert "nothing to play" in capsys.readouterr().err


def _tail_peak(path, seconds=0.05):
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        return np.abs(a[-int(seconds * w.getframerate()) :]).max(), np.abs(a).max()


IPOPT_LOG = (
    "iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls\n"
    "   0  1.0e+00 1.00e+00 1.00e+00   0.0 0.00e+00    -  0.00e+00 0.00e+00   0\n"
    "   1  1.0e+00 1.00e-01 1.00e-01   0.0 0.00e+00    -  0.00e+00 0.00e+00   0\n"
)


@pytest.mark.parametrize(
    "ending",
    ["EXIT: Optimal Solution Found.\n", "EXIT: Maximum Number of Iterations Exceeded.\n", ""],
)
def test_every_ending_fades_to_silence(tmp_path, ending):
    log = tmp_path / "run.out"
    log.write_text(IPOPT_LOG + ending)
    wav = tmp_path / "run.wav"
    # Two iterations at the default pace would end before the sound fades in.
    main([str(log), "--wav", str(wav), "--pace", "0.06"])
    tail, peak = _tail_peak(wav)
    assert peak > 1000 and tail == 0


def test_only_one_voice_sounds_and_follows_its_own_measure():
    from kktone.mapping import parse_voices

    primal = Mapper(voices=parse_voices("primal"))
    primal.iterate(it(1.0, 1.0))
    t = primal.iterate(it(1e-7, 1e-2))  # feasible, not yet optimal
    assert t.amp[FEAS] > 0 and t.amp[OPT] == 0
    assert t.amp[LOCK] > 0  # locked on feasibility alone
    ring = primal.cadence(Termination("ipopt", True, ""))[0][0]
    assert ring.amp[FEAS] > 0 and ring.amp[OPT] == 0

    dual = Mapper(voices=parse_voices("dual"))
    dual.iterate(it(1.0, 1.0))
    t = dual.iterate(it(1e-7, 1e-2))
    assert t.amp[FEAS] == 0 and t.amp[OPT] > 0 and t.amp[LOCK] == 0


def test_only_rejects_unknown_voices(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["demo", "uno", "--only", "slack", "--wav", str(tmp_path / "x.wav")])
    assert exc.value.code == 2
    assert "unknown voice" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [None, "-v", "--verbose"])
def test_solver_output_is_echoed_only_when_verbose(tmp_path, capsys, flag):
    log = tmp_path / "run.out"
    log.write_text(IPOPT_LOG + "EXIT: Optimal Solution Found.\n")
    argv = [str(log), "--wav", str(tmp_path / "run.wav")] + ([flag] if flag else [])
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert ("EXIT: Optimal Solution Found." in out) is (flag is not None)


def _solo_spectrum(slot, seconds=1.0, sr=44100):
    """Render one voice alone, held still and dull, and return its spectrum."""
    s = Synth(sample_rate=sr)
    t = Targets(glide=0.001)
    t.freq[:] = 220.0
    t.amp[slot] = 0.3
    s.set_targets(t)
    s.render(sr // 10)  # let the glide settle
    out = np.concatenate([s.render(1024) for _ in range(int(seconds * sr / 1024))])
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    return np.fft.rfftfreq(len(out), 1 / sr), spec


def test_voices_sway_only_far_from_tolerance():
    m = Mapper()
    far, near = m.iterate(it(1.0, 1.0)), m.iterate(it(1e-7, 1e-7))
    assert far.sway[FEAS] == far.sway[OPT] == 1.0
    assert near.sway.max() == 0


def test_a_voice_falls_back_when_its_measure_stops_changing():
    m = Mapper()
    first = m.iterate(it(1.0, 1.0))
    assert first.news[FEAS] == first.news[OPT] == 1.0
    t = m.iterate(it(1.0, 1e-2))  # only optimality moves
    assert t.news[FEAS] == 0 and t.news[OPT] == 1.0
    # Changes too small to hear one by one add up.
    assert max(m.iterate(it(1.0, 1e-2 * 0.96**k)).news[OPT] for k in range(1, 20)) > 0
    # A new phase is news for every voice.
    assert m.iterate(it(1.0, 5e-3, restoration=True)).news.min() == 1.0
    m.iterate(it(1e-7, 1e-7))
    assert m.iterate(it(3e-8, 5e-8)).news.max() == 0  # already converged

    def peak(s, seconds):
        return max(np.abs(s.render(512)).max() for _ in range(int(seconds * s.sr / 512)))

    s, m = Synth(), Mapper()
    s.set_targets(m.iterate(it(1.0, 1.0)))
    loud = peak(s, 0.5)
    for _ in range(80):  # eight seconds of a stalled solver
        s.set_targets(m.iterate(it(1.0, 1.0)))
        quiet = peak(s, 0.1)
    assert 0.05 * loud < quiet < 0.4 * loud
    s.set_targets(m.iterate(it(1.0, 1e-3)))
    assert peak(s, 0.5) > 2 * quiet  # and it speaks up again at once


def _level(f, spec, hz):
    return spec[np.abs(f - hz) < 8].max()


def test_each_voice_has_its_own_instrument():
    f, moan = _solo_spectrum(FEAS)
    f, cry = _solo_spectrum(OPT)
    # The moan is rounded, with a 3rd harmonic; the cry is thin, without one.
    assert _level(f, moan, 440) > 1.5 * _level(f, cry, 440)
    assert _level(f, moan, 660) > 10 * _level(f, cry, 660)

    f, bar = _solo_spectrum(COMPL)
    # The bar rings at 4x its pitch, with no 2nd or 3rd harmonic.
    assert _level(f, bar, 880) > 10 * max(_level(f, bar, 440), _level(f, bar, 660))
