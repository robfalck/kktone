# kktone

Listen to an optimizer converge.

Sorting-algorithm visualizations play a tone for each comparison, so you can
hear the algorithm work. An AIM-9 Sidewinder's seeker growls in the pilot's
headset and climbs to a steady tone as it closes on a lock. kktone does the
same for a nonlinear optimizer. Pipe your solver's output through it and
feasibility and optimality become a chord: sour and growling while the
solver is far from a solution, in tune and clear as it converges.

kktone currently understands **IPOPT**, **SNOPT** and **Uno** output.

The name is KKT plus tone. The Karush–Kuhn–Tucker conditions (feasibility,
stationarity and complementarity) are what you hear.

## What you hear

| Measure | Voice | Far from tolerance | At tolerance |
|---|---|---|---|
| Feasibility (IPOPT `inf_pr`, SNOPT `Feasible`, Uno `Infeas`) | root | detuned flat, growling, buzzy | in tune, steady, pure |
| Optimality (IPOPT `inf_du`, SNOPT `Optimal`, Uno `Statio`) | fifth (3:2) | detuned sharp, growling, buzzy | in tune, steady, pure |
| Complementarity (Uno `Compl`) | major third (5:4) | detuned, growling | in tune |

- **Progress** for each measure runs on a log scale from the worst value
  seen so far to its tolerance.
- **Detuning**: the root and the fifth are pulled in opposite directions, so
  an unconverged chord beats and sounds sour. It comes into tune as both
  measures fall, and you can hear which one is lagging.
- **Growl**: a deep, fast amplitude flutter and a low noise rumble that slow
  and fade as the solution closes in. This is the Sidewinder part.
- **Pitch**: the whole chord climbs up to an octave, following the
  least-converged measure.
- **Lock**: once every measure is inside its tolerance, an octave voice joins
  the in-tune chord.
- **Restoration**: in IPOPT's restoration phase (`r` iterations) or Uno's
  `FEAS` phase, a minor third darkens the chord.
- **Ticks**: a short blip on every iteration, like the comparisons in a
  sorting visualization.
- **Termination**: on success the chord resolves and rings out. On failure
  it sags, sours and fades.

To learn the voices, play each measure on its own. With `--only`, the climb
in pitch and the lock follow only the measures you hear:

```
kktone demo ipopt --only primal     # feasibility alone
kktone demo ipopt --only dual       # optimality alone
kktone demo ipopt                   # both together
```

Each iteration sounds for at least `--pace` seconds (0.06 by default). A
solver that prints a hundred iterations in a millisecond is still heard as a
hundred steps. A slower solver is heard at its own speed.

## Install

With [pixi](https://pixi.sh). The default environment includes cyipopt and
unopy for the examples:

```
pixi install
pixi run demo uno
```

Or with pip. kktone itself needs only numpy and sounddevice:

```
pip install -e .
```

## Use

```
python my_optimization.py | kktone          # listen to piped output
kktone run -- python my_optimization.py     # run a command and listen
kktone IPOPT.out                            # replay a finished log
kktone --follow SNOPT_print.out             # listen while a log is written
kktone demo uno-infeasible                  # replay a bundled log
kktone IPOPT.out --wav ipopt.wav            # render to a WAV file instead
```

The solver output still goes to your terminal (use `-q` to silence it).
kktone exits with 0 if the solver reported success and 1 if it reported a
failure. `kktone run` exits with the command's own status.

Options:

| Option | Meaning |
|---|---|
| `--solver {auto,ipopt,snopt,uno}` | output format; detected by default |
| `--pace S` | least seconds each iteration sounds |
| `--feas-tol`, `--opt-tol` | tolerances; by default read from the solver's output, else the solver's defaults |
| `--base HZ` | starting root pitch (196 Hz, a G) |
| `--volume` | 0 to 1 |
| `--only VOICES` | play only some measures: `feasibility` (or `primal`), `optimality` (or `dual`), `complementarity` (or `compl`), comma-separated |
| `--no-ticks` | no per-iteration blip |
| `--wav PATH` | render offline instead of playing |
| `--device` | sounddevice output device |

### Buffering

Compiled solvers write to a pipe in buffered chunks rather than line by
line. On Linux and macOS, `kktone run` gives the command a pseudo-terminal so
lines arrive as they are printed. On Windows, and with a plain `|` pipe,
output can arrive in bursts. The pacing spreads a burst back out, so you hear
every iteration, just a little late. For Python scripts, `kktone run` sets
`PYTHONUNBUFFERED`. Use `python -u` when piping. Following a log file with
`--follow` also works for solvers that write to a file, such as pyoptsparse's
`SNOPT_print.out` or IPOPT's `output_file`.

### From Python

```python
from kktone import Sonifier

with Sonifier(feas_tol=1e-6, opt_tol=1e-6) as tone:
    for viol, kkt in history:
        tone.update(feasibility=viol, optimality=kkt)
    tone.finish(success=True)
```

## Examples

`examples/hs071_ipopt.py` and `examples/hs071_uno.py` solve Hock–Schittkowski
problem 71 with IPOPT (cyipopt) and Uno (unopy):

```
pixi run hs071-ipopt
pixi run hs071-uno
```

Add `--infeasible` to hear a failure. It raises every lower bound to 4, so the
sum of squares is at least 64 but must equal 40. IPOPT falls into its
restoration phase and stops at a point of local infeasibility:

```
pixi run kktone run -- python examples/hs071_ipopt.py --infeasible
pixi run kktone run -- python examples/hs071_uno.py ipopt --infeasible
```

## Samples

`src/kktone/samples/` holds the logs `kktone demo` plays. When `--pace` is
not given, a demo stretches short logs to at least 3 seconds.

| Sample | Run | Ends |
|---|---|---|
| `ipopt` | real IPOPT, a dymos collocation problem, 530 iterations | success |
| `ipopt-infeasible` | real IPOPT, infeasible HS071, 12 iterations, 6 in restoration | failure: local infeasibility |
| `uno` | real Uno, HS071, filterslp preset, 44 iterations | success |
| `uno-infeasible` | real Uno, infeasible HS071, ipopt preset, 11 iterations, 4 in the feasibility phase | failure: infeasible stationary point |
| `snopt` | **synthetic**, see below | success |

`snopt.log` was written in SNOPT 7's major-iteration log format to exercise
the parser, because no SNOPT run was at hand. Replace it with a real
`SNOPT_print.out` excerpt.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), including how to add a solver.

## License

MIT. See [LICENSE](LICENSE).
