# kktone

Listen to an optimizer converge.

Sorting-algorithm visualizations play a tone for each comparison, so you can
hear the algorithm work. An AIM-9 Sidewinder's seeker growls in the pilot's
headset and climbs to a steady tone as it closes on a lock. kktone does the
same for a nonlinear optimizer. Pipe your solver's output through it and
feasibility and optimality become a chord: sour and growling while the
solver is far from a solution, in tune and clear as it converges.

kktone understands **IPOPT**, **SNOPT** and **Uno** output.

The name is KKT plus tone. The Karush–Kuhn–Tucker conditions (feasibility,
stationarity and complementarity) are what you hear.

## Install

kktone is not on PyPI yet. Install it with pip straight from GitHub:

```
pip install git+https://github.com/robfalck/kktone.git
```

That needs Python 3.12 or later. kktone itself depends only on numpy and
sounddevice.

To work on kktone, clone it and use [pixi](https://pixi.sh). The default
environment also installs cyipopt and unopy, for the examples:

```
git clone https://github.com/robfalck/kktone.git
cd kktone
pixi install
```

The commands below are written as `kktone …`. In the pixi environment, run
them as `pixi run kktone …`. On Linux, sounddevice needs the PortAudio
library: `sudo apt install libportaudio2` or your distribution's equivalent.
The pixi environment includes it.

## Try it

The bundled demos replay real solver logs:

```
kktone demo ipopt                 # a successful optimization
kktone demo uno                   # another, shorter one
kktone demo ipopt-infeasible      # a failed optimization
kktone demo uno-infeasible        # another failed one
```

Press Ctrl-C to stop. See [Samples](#samples) for what each demo is.

## Use

```
python my_optimization.py | kktone          # listen to piped output
kktone run -- python my_optimization.py     # run a command and listen to it
kktone IPOPT.out                            # replay a finished log
kktone --follow SNOPT_print.out             # listen while a log is written
kktone IPOPT.out --wav ipopt.wav            # render to a WAV file instead
```

kktone plays the solver's output without printing it; `-v` (`--verbose`)
echoes it to the terminal as well. kktone exits with 0 if the solver reported
success and 1 if it reported a failure.
`kktone run` exits with the command's own status.

### Live and replayed

When kktone listens to a solver through a pipe, `kktone run` or `--follow`, you
hear each iteration as it arrives. The sound never falls behind the solver or
holds it up: when iterations come faster than the ear can follow, the chord
goes straight to the newest one. A solve that takes only milliseconds is over
before you can hear more than the closing chord.

A finished log, a demo or a WAV file is instead played at `--pace`, with each
iteration sounding for at least 0.01 seconds by default. To hear every step of
a fast solve, save its output and replay it:

```
python my_optimization.py > solve.log
kktone solve.log --pace 0.2
```

| Option | Meaning |
|---|---|
| `--solver {auto,ipopt,snopt,uno}` | output format; detected by default |
| `--pace S` | least seconds each iteration sounds in a replay or WAV file (0.01; demos stretch short logs to 3 s); ignored when listening live |
| `--only VOICES` | play only some measures: `feasibility` (or `primal`), `optimality` (or `dual`), `complementarity` (or `compl`), comma-separated; or `clicks` for just the clicks |
| `--feas-tol`, `--opt-tol` | tolerances; by default read from the solver's output, else the solver's defaults |
| `--base HZ` | base pitch, the reference each voice is tuned from (196 Hz, a G); feasibility sounds an octave below it |
| `--volume` | 0 to 1 (0.5) |
| `--no-ticks` | no blip on each iteration |
| `-v`, `--verbose` | echo the solver's output to the terminal |
| `--wav PATH` | render to a file instead of playing |
| `--device` | sounddevice output device; `python -m sounddevice` lists them |

### Buffering

Compiled solvers may write to a pipe in buffered chunks rather than line by
line. On Linux and macOS, `kktone run` gives the command a pseudo-terminal, so
lines arrive as they are printed. On Windows, and with a plain `|` pipe,
a solver that does not flush its output arrives in bursts, and you hear the
newest iteration of each burst. `kktone run` makes Python scripts
unbuffered; use `python -u` when piping one. Solvers that write to a log
file, such as pyoptsparse's `SNOPT_print.out` or IPOPT's `output_file`, can
be followed with `--follow`.

### Uno's extended statistics

By default Uno prints neither step lengths nor trial counts, so kktone can't
tell a good iteration from a poor one and only failed subproblems sound
dirty. Turn on `print_extended_statistics` to hear the rest:

```python
solver.set_option("print_extended_statistics", True)
```

### From Python

```python
from kktone import Sonifier

with Sonifier(feas_tol=1e-6, opt_tol=1e-6) as tone:
    while not converged:
        viol, kkt = step()
        tone.update(feasibility=viol, optimality=kkt)
    tone.finish(success=True)
```

This suits solvers that don't print a usable log, through their callbacks.
Updates are heard as they come; to replay a stored history, give `Sonifier` a
`pace`, such as `pace=0.06`.

`update` also takes a `quality` from 0 (stuck) to 1 (clean), heard in the
iteration's tick. `step_quality` works one out from a step length, a number of
trial points or both:

```python
from kktone import step_quality

tone.update(feasibility=viol, optimality=kkt, quality=step_quality(step=0.25, trials=3))
```

## What you hear

| Measure | Voice | Instrument | Far from tolerance | At tolerance |
|---|---|---|---|---|
| Feasibility (IPOPT `inf_pr`, SNOPT `Feasible`, Uno `Infeas`) | an octave below the base (1:2) | a whale's moan | detuned flat, growling, swaying slowly | in tune, steady, pure |
| Optimality (IPOPT `inf_du`, SNOPT `Optimal`, Uno `Statio`) | a fifth above the base (3:2) | a whale's cry | detuned sharp, growling, swaying faster | in tune, steady, pure |
| Complementarity (Uno `Compl`) | a major third above the base (5:4) | mallet bar | detuned, growling | in tune |

- **Progress** for each measure runs on a log scale from the worst value
  seen so far to its tolerance.
- **Detuning**: the feasibility and optimality voices are pulled in opposite directions, so
  an unconverged chord beats and sounds sour. It comes into tune as the
  measures fall, and you can hear which one is lagging.
- **Growl**: a deep, fast amplitude flutter and a low rumble that slow and
  fade as the solution closes in. This is the Sidewinder part.
- **Loudness**: a voice is loud when its measure changes. When it doesn't, or
  between the iterations of a slow solver, the voice falls back to a quarter
  of its level within a few seconds, so a long stall doesn't wear on you.
- **Pitch**: each voice climbs an octave as its own measure converges. A
  lagging measure stays low while the others go on up, and they meet in the
  chord once all have converged.
- **Lock**: once every measure is inside its tolerance, an octave voice joins
  the in-tune chord.
- **Restoration**: during IPOPT's restoration phase (`r` iterations) or Uno's
  `FEAS` phase, a minor third darkens the chord.
- **Ticks**: a short blip on every iteration, like the comparisons in a
  sorting visualization. It is always the same sound, like a drop of water, and
  how dirty it is tells you how good the iteration was: clean for a full step
  accepted at once, more distorted as the step gets shorter or takes more tries.
  Its pitch climbs with the least-converged measure. IPOPT iterations are rated
  by `alpha_pr` and `ls`, SNOPT's by `Step`. Uno's are rated by `LS` or `TR` and
  `Steplength`, which it prints only with an option on (see
  [Uno's extended statistics](#unos-extended-statistics)).
- **Termination**: on success the chord resolves and rings out. On failure
  it sags, sours and fades.

### Learning the voices

Play each measure on its own with `--only`. The clicks' pitch, the lock and
the closing chord then follow only the measures you hear:

```
kktone demo ipopt --only primal     # feasibility alone
kktone demo ipopt --only dual       # optimality alone
kktone demo ipopt                   # both together
kktone demo uno --only compl        # complementarity, which only Uno reports
```

`--only clicks` silences the voices and the closing chord, leaving just the
click on each iteration, to listen to the quality of the steps:

```
kktone demo ipopt --only clicks --pace 0.1
```

## Examples

`examples/hs071_ipopt.py` and `examples/hs071_uno.py` solve Hock–Schittkowski
problem 71 with IPOPT (cyipopt) and Uno (unopy):

```
pixi run hs071-ipopt
pixi run hs071-uno
```

`--infeasible` makes the problem infeasible: it raises every lower bound to
4, so the sum of squares is at least 64 but must equal 40. Both solvers fall
into a restoration phase and stop at an infeasible point:

```
kktone run -- python examples/hs071_ipopt.py --infeasible
kktone run -- python examples/hs071_uno.py ipopt --infeasible
```

`hs071_uno.py` takes a Uno preset as its first argument: `filtersqp` (the
default), `ipopt` or `filterslp`.

## Samples

`kktone/samples/` holds the logs the demos play.

| Demo | Run | Ends |
|---|---|---|
| `ipopt` | IPOPT on a dymos collocation problem, 530 iterations | success |
| `ipopt-infeasible` | IPOPT on infeasible HS071, 12 iterations, 6 in restoration | failure: local infeasibility |
| `uno` | Uno on HS071, filterslp preset, 44 iterations | success |
| `uno-infeasible` | Uno on infeasible HS071, ipopt preset, 11 iterations, 4 in the feasibility phase | failure: infeasible stationary point |
| `snopt` | **synthetic**, see below | success |

All are real runs except `snopt`, which was written in SNOPT 7's
major-iteration log format to exercise the parser, because no SNOPT run was
at hand. It should be replaced with a real `SNOPT_print.out` excerpt.

## Tuning the sound

The pitches, loudness, growl, clicks, endings and instruments are set in
[`kktone/constants.py`](kktone/constants.py), each with a note on what it does.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), including how to add a solver.

## License

MIT. See [LICENSE](LICENSE).
