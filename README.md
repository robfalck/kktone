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

## Hear it

Each video plots a demo's convergence history, with a cursor that follows the
sound:

- [uno.mp4](docs/media/uno.mp4): Uno solves HS071.
- [ipopt-infeasible.mp4](docs/media/ipopt-infeasible.mp4): IPOPT fails on an
  infeasible problem, by way of its restoration phase.

## Install

kktone is not on PyPI yet. Install it with pip straight from GitHub:

```
pip install git+https://github.com/robfalck/kktone.git
```

That needs Python 3.12 or later. kktone itself depends only on numpy and
sounddevice. The repository is private for now, so pip needs your GitHub
credentials, through git's credential helper or an SSH URL:

```
pip install git+ssh://git@github.com/robfalck/kktone.git
```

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

The solver's output still goes to your terminal; `-q` silences it. kktone
exits with 0 if the solver reported success and 1 if it reported a failure.
`kktone run` exits with the command's own status.

Each iteration sounds for at least `--pace` seconds, 0.06 by default. A
solver that prints a hundred iterations in a millisecond is still heard as a
hundred steps, and a slower solver is heard at its own speed.

| Option | Meaning |
|---|---|
| `--solver {auto,ipopt,snopt,uno}` | output format; detected by default |
| `--pace S` | least seconds each iteration sounds (0.06; demos stretch short logs to 3 s) |
| `--only VOICES` | play only some measures: `feasibility` (or `primal`), `optimality` (or `dual`), `complementarity` (or `compl`), comma-separated |
| `--feas-tol`, `--opt-tol` | tolerances; by default read from the solver's output, else the solver's defaults |
| `--base HZ` | starting root pitch (196 Hz, a G) |
| `--volume` | 0 to 1 (0.5) |
| `--no-ticks` | no blip on each iteration |
| `--wav PATH` | render to a file instead of playing |
| `--device` | sounddevice output device; `python -m sounddevice` lists them |

### Buffering

Compiled solvers write to a pipe in buffered chunks rather than line by
line. On Linux and macOS, `kktone run` gives the command a pseudo-terminal, so
lines arrive as they are printed. On Windows, and with a plain `|` pipe,
output can arrive in bursts; the pacing spreads a burst back out, so you hear
every iteration, just a little late. `kktone run` makes Python scripts
unbuffered; use `python -u` when piping one. Solvers that write to a log
file, such as pyoptsparse's `SNOPT_print.out` or IPOPT's `output_file`, can
be followed with `--follow`.

### From Python

```python
from kktone import Sonifier

with Sonifier(feas_tol=1e-6, opt_tol=1e-6) as tone:
    for viol, kkt in history:
        tone.update(feasibility=viol, optimality=kkt)
    tone.finish(success=True)
```

This suits solvers that don't print a usable log, through their callbacks.

## What you hear

| Measure | Voice | Far from tolerance | At tolerance |
|---|---|---|---|
| Feasibility (IPOPT `inf_pr`, SNOPT `Feasible`, Uno `Infeas`) | root | detuned flat, growling, buzzy | in tune, steady, pure |
| Optimality (IPOPT `inf_du`, SNOPT `Optimal`, Uno `Statio`) | fifth (3:2) | detuned sharp, growling, buzzy | in tune, steady, pure |
| Complementarity (Uno `Compl`) | major third (5:4) | detuned, growling | in tune |

- **Progress** for each measure runs on a log scale from the worst value
  seen so far to its tolerance.
- **Detuning**: the root and the fifth are pulled in opposite directions, so
  an unconverged chord beats and sounds sour. It comes into tune as the
  measures fall, and you can hear which one is lagging.
- **Growl**: a deep, fast amplitude flutter and a low rumble that slow and
  fade as the solution closes in. This is the Sidewinder part.
- **Pitch**: the whole chord climbs up to an octave, following the
  least-converged measure.
- **Lock**: once every measure is inside its tolerance, an octave voice joins
  the in-tune chord.
- **Restoration**: during IPOPT's restoration phase (`r` iterations) or Uno's
  `FEAS` phase, a minor third darkens the chord.
- **Ticks**: a short blip on every iteration, like the comparisons in a
  sorting visualization.
- **Termination**: on success the chord resolves and rings out. On failure
  it sags, sours and fades.

### Learning the voices

Play each measure on its own with `--only`. The climb in pitch, the lock and
the closing chord then follow only the measures you hear:

```
kktone demo ipopt --only primal     # feasibility alone
kktone demo ipopt --only dual       # optimality alone
kktone demo ipopt                   # both together
kktone demo uno --only compl        # complementarity, which only Uno reports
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

`src/kktone/samples/` holds the logs the demos play.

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

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), including how to add a solver.

## License

MIT. See [LICENSE](LICENSE).
