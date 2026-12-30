# Contributing to kktone

Contributions come as pull requests against `main`. CI runs the tests on
Linux, macOS and Windows, and ruff's lint and format checks, and everything
must pass.

## Setup

```
pixi install
pixi run test
pixi run lint
pixi run format
```

`pixi run format` rewrites files in place. CI runs `ruff format --check`, so
format before you commit.

## Lint rules

ruff checks style (pycodestyle, import order, outdated syntax), likely bugs,
NumPy usage, ruff's own rules, and security, through its port of bandit (the
`S` rules). The rule set is in `[tool.ruff.lint]` in `pyproject.toml`.

Fix a security finding rather than silence it. Where the flagged code is
deliberate, silence that one line with `# noqa: <rule>` and say why in a
comment next to it, as `kktone/cli.py` does for `kktone run` starting the
user's command. Don't add security rules to the file-wide ignores; the only
one there is `assert` in the tests.

## Adding a solver

kktone has no plugin system. A new solver is a parser in
`kktone/parsers.py` plus a real log of that solver, added by pull request.
The sound side needs no change: every parser reduces its solver's output to
the same few measures, and the mapping turns those into sound.

### 1. Get real logs

Start from real output, not output written by hand. You need at least one run
that converges, and ideally one that fails (an infeasible problem, or an
iteration limit). Save them as `kktone/samples/<solver>.log` and
`kktone/samples/<solver>-<variant>.log`, for example `knitro.log` and
`knitro-infeasible.log`. A name containing `infeasible` tells the tests that
the run must end in failure and must enter a restoration phase. Use another
variant name, such as `knitro-maxiter`, for a failure without restoration.

Trim a long log if you like, but keep it a real run: the header, the
iteration rows and the termination message, as the solver printed them. Check
it for anything that shouldn't be published, such as local paths, user names
or licence keys. The one synthetic sample, `snopt.log`, is a gap to fill, not
a model to follow.

Every bundled sample becomes a demo (`kktone demo knitro`) with no extra code.

### 2. Write the parser

Subclass `Parser` and implement `_feed(line)`. It is called once per line and
returns:

- an `Iterate` for each row of the major iteration log, carrying
  `feasibility` (primal infeasibility), `optimality` (dual infeasibility or
  stationarity) and, if the solver reports it, `complementarity`. Set
  `restoration=True` during a feasibility restoration phase.
  If the solver prints them, also set `step` (the fraction of the full step
  taken) and `trials` (points tried, 1 if the first was accepted); see
  "Rate the iterations" below.
- a `Termination` when the solver says how it finished. `success` must mean
  the solver claims a solution. Read the solver's documentation for the
  status codes: some report a normal finish at an infeasible point with a
  word like "success". Uno does, which is why `UnoParser` waits for its
  `Solution status` line.
- `None` for every other line.

Also set:

- `name`, which is the `--solver` value and the sample prefix;
- `default_tolerances`, the solver's default feasibility and optimality
  tolerances;
- optionally, code that reads the tolerances from the solver's printed
  options into `self.tolerances`, as the IPOPT, SNOPT and Uno parsers do.

Then add the class to `PARSERS` at the bottom of the file. `--solver`,
auto-detection and the tests pick it up from there.

The three existing parsers show three ways to read a table:

| Parser | Finds the values by |
|---|---|
| `IpoptParser` | one regular expression per row |
| `UnoParser` | column names read from the header |
| `SnoptParser` | character positions under the header words, for tables that leave cells blank |

Rows can hold placeholders, such as Uno's `-` on the row where it switches
phase. Return `None` for those rather than an `Iterate` with NaN values.

#### Rate the iterations

The click on each iteration says how good it was, from 0 (stuck: a dirty,
distorted click) to 1 (a clean one). Do the first of these that fits the solver:

- **It prints a step length or a trial count.** Set `step`, `trials` or both on
  the `Iterate`, and the base class rates them with `step_quality`. Leave them
  as `None` on a row with no step, such as the starting point.
- **It is better judged another way.** Override `quality(self, it)`, which
  `feed` calls for every `Iterate`. For example, a trust-region solver that
  prints the ratio of actual to predicted reduction could keep it in `_feed`
  and rate it:

  ```python
  def quality(self, it):
      return min(1.0, max(0.0, self.ratio))
  ```

- **It prints nothing of the kind.** Do nothing. The quality is `None`, and
  every click is clean.

Rate how the step went, not how converged the point is: the voices already say
that.

### 3. Keep auto-detection safe

Without `--solver`, kktone tries every parser on each line and locks onto the
first one that recognizes something. Detection reads the content, not the file
name, so two solvers that both write `.out` or `.sum` files are fine. Two
solvers whose output looks alike are not.

The rules:

- **Stay inactive until you see your solver's own header.** Set
  `self.active = True` only on a line no other solver prints, such as IPOPT's
  `iter objective inf_pr inf_du`. Ignore numeric rows until then: a bare
  table of numbers belongs to nobody.
- **Match narrowly.** Anchor the patterns, and match several header words
  together rather than one common word like `Iter` or `Objective`.
- **Be careful with termination lines.** A generic message such as
  "Optimization status:" can come from other tools. Where you can, accept it
  only after your header has been seen.

`test_parsers_ignore_other_solvers_logs` enforces this. It runs every parser
over every other solver's samples and fails if a parser claims a single line.
Adding your parser and samples tests yours against every existing log, and
every existing parser against yours. If it fails, tighten the patterns rather
than reordering `PARSERS`.

`--solver` always bypasses detection, for output that no parser can identify
on its own.

### 4. Tests

The sample tests in `tests/test_parsers.py` run over every bundled log, so a
new sample is covered without new test code. They check that the log parses
to at least 10 iterations followed by exactly one termination, that the
outcome matches the sample's name, and that auto-detection picks your solver.

Add focused tests for anything a sample doesn't exercise: a restoration
phase, placeholder rows, each kind of termination, tolerances read from the
options. Short inline snippets of real output work well; see the IPOPT, Uno
and SNOPT tests.

### 5. Documentation

Add the solver to the README: the list of supported solvers, the table of
which columns are feasibility and optimality, and the samples table.

### Solvers without a usable log

Some solvers don't print per-iteration feasibility and optimality at all.
scipy's SLSQP is one. No parser can help with those. Use the `Sonifier` class
from the solver's callback instead (see the README).
