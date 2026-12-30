"""Line parsers that turn solver console output into convergence events.

Each parser is fed one line at a time and returns an :class:`Iterate` when the
line is an iteration of the major log, a :class:`Termination` when the solver
reports how it finished, or ``None`` for everything else. Parsers ignore
numeric rows until they have seen their solver's column header, so other
output interleaved on the same stream is not mistaken for an iteration.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?"


@dataclass
class Iterate:
    """One iteration of a solver's major log."""

    solver: str
    iteration: int
    feasibility: float
    optimality: float
    complementarity: float | None = None
    objective: float | None = None
    restoration: bool = False
    #: Fraction of the full step that was taken, when the solver reports it.
    step: float | None = None
    #: Trial points the step took, 1 being accepted at once, when reported.
    trials: int | None = None
    #: How good the iteration was, from 0 (stuck) to 1 (a clean, full step);
    #: heard in its click. ``None`` is unknown. See :meth:`Parser.quality`.
    quality: float | None = None
    #: Tolerances read from the solver's own output, when it printed them.
    tolerances: Tolerances | None = None


@dataclass
class Termination:
    """How the solver finished."""

    solver: str
    success: bool
    message: str


@dataclass
class Tolerances:
    """Convergence tolerances a parser has read from the solver's option listing."""

    feasibility: float | None = None
    optimality: float | None = None


def to_float(text: str) -> float:
    """Parse a solver-printed number; Fortran ``D`` exponents and parentheses allowed."""
    text = text.strip().strip("()").replace("D", "E").replace("d", "e")
    try:
        return float(text)
    except ValueError:
        return math.nan


#: Factors of ten a step can be cut by before its quality reaches 0.
QUALITY_DECADES = 4.0


def step_quality(step: float | None = None, trials: int | None = None) -> float | None:
    """Rate an iteration from 0 (stuck) to 1 (a full step, accepted at once).

    ``step`` is the fraction of the full step taken, rated on a log scale: 1 for
    a full step, 0.5 for a hundredth of one, 0 for a ten-thousandth or less.
    ``trials`` counts the points tried; each after the first costs as much as
    halving the step. Given both, the worse one counts. Given neither, the
    quality is unknown, ``None``.
    """
    lost = []  # factors of ten
    if step is not None and not math.isnan(step):
        lost.append(-math.log10(step) if step > 0 else math.inf)
    if trials is not None:
        lost.append((trials - 1) * math.log10(2.0))
    if not lost:
        return None
    return min(1.0, max(0.0, 1.0 - max(lost) / QUALITY_DECADES))


class Parser:
    """Base class for solver output parsers.

    A subclass implements :meth:`_feed`, and may override :meth:`quality`.
    """

    name = "generic"
    #: Tolerances used when neither the user nor the output gives one.
    default_tolerances = Tolerances(1e-6, 1e-6)

    def __init__(self) -> None:
        self.tolerances = Tolerances()
        self.active = False

    def feed(self, line: str) -> Iterate | Termination | None:
        """Parse one line of output."""
        event = self._feed(line)
        if isinstance(event, Iterate):
            event.tolerances = Tolerances(self.tolerances.feasibility, self.tolerances.optimality)
            if event.quality is None:
                event.quality = self.quality(event)
        return event

    def quality(self, it: Iterate) -> float | None:
        """Rate an iteration from 0 (stuck) to 1 (clean), or ``None`` if unknown.

        The default rates ``it.step`` and ``it.trials`` with :func:`step_quality`.
        Override it for a solver whose iterations are better judged another way,
        such as by a trust region's ratio of actual to predicted reduction.
        """
        return step_quality(it.step, it.trials)

    def _feed(self, line: str) -> Iterate | Termination | None:
        raise NotImplementedError


class IpoptParser(Parser):
    """IPOPT's iteration log: ``iter objective inf_pr inf_du lg(mu) ...``.

    ``inf_pr`` is the feasibility measure and ``inf_du`` the optimality
    measure. A trailing ``r`` on the iteration number marks the restoration
    phase. ``alpha_pr`` is the step and ``ls`` the number of trials; iteration
    0, the starting point, has no step.
    """

    name = "ipopt"
    default_tolerances = Tolerances(1e-8, 1e-8)

    _header = re.compile(r"^\s*iter\s+objective\s+inf_pr\s+inf_du")
    # A negative objective fills the space after the ``r``: ``124r-9.5946287e-02``.
    _row = re.compile(rf"^\s*(\d+)(?:(r)\s*|\s+)({_NUM}|nan|inf)\s+(\S+)\s+(\S+)\s", re.IGNORECASE)
    # After inf_du: lg(mu), ||d||, lg(rg), alpha_du, alpha_pr with a letter, and ls.
    _step = re.compile(rf"\s*(?:\S+\s+){{4}}({_NUM})[^\s\d]?\s*(\d+)")
    _exit = re.compile(r"^\s*EXIT:\s*(.*?)\s*$")
    _tol = re.compile(rf"^\s*tol\s*=\s*({_NUM})")
    _success = ("Optimal Solution Found", "Solved To Acceptable Level")

    def _feed(self, line):
        if m := self._tol.match(line):
            tol = to_float(m.group(1))
            self.tolerances = Tolerances(tol, tol)
            return None
        if self._header.match(line):
            self.active = True
            return None
        if m := self._exit.match(line):
            msg = m.group(1)
            return Termination(self.name, any(s in msg for s in self._success), msg)
        if self.active and (m := self._row.match(line)):
            s = self._step.match(line, m.end())
            trials = int(s.group(2)) if s else 0
            return Iterate(
                self.name,
                int(m.group(1)),
                feasibility=to_float(m.group(4)),
                optimality=to_float(m.group(5)),
                objective=to_float(m.group(3)),
                restoration=bool(m.group(2)),
                step=to_float(s.group(1)) if s and trials else None,
                trials=trials or None,
            )
        return None


class UnoParser(Parser):
    """Uno's iteration log: ``Iter Phase Objective Infeas Statio Compl ...``.

    Columns are fixed-width and located by name from the header, so presets and
    options that add or drop columns still parse. ``Infeas`` is feasibility,
    ``Statio`` optimality and ``Compl`` complementarity; phase ``FEAS`` is the
    feasibility restoration phase.

    With Uno's ``print_extended_statistics`` option on, iterations are rated.
    ``LS`` or ``TR`` counts the trials, and a line search prints its
    ``Steplength``. A trust region's ``Radius`` is not used: each rejected trial
    already shrinks it, and it also shrinks as an SLP method converges normally,
    which is no fault of the step. With or without the option, a row that ends in
    a failure, such as ``infeasible`` or ``small step length``, has no measures to
    play, so the iteration that recovers from it is rated 0.

    Uno reports ``Optimization status: Success`` whenever its algorithm ended
    normally, including at an infeasible stationary point; whether the point
    solves the problem is on the ``Solution status`` line that follows. Only a
    feasible KKT point counts as success.
    """

    name = "uno"
    default_tolerances = Tolerances(1e-8, 1e-8)

    _header = re.compile(r"^\s*Iter\s+(?:\S.*\s)?Phase\s+")
    _column = re.compile(r"\S+(?: \S+)*")  # one space can be part of a name: "Prim reg"
    _status = re.compile(r"^\s*Optimization status:\s*(.*?)\s*$")
    _solution = re.compile(r"^\s*Solution status:\s*(.*?)\s*$")
    _tol = re.compile(rf"^\s*(primal_tolerance|tolerance)\s*=\s*({_NUM})")
    _dual_tol = re.compile(rf"^\s*dual_tolerance\s*=\s*({_NUM})")

    def __init__(self):
        super().__init__()
        self.columns: dict[str, slice] = {}
        self._optimization_status: str | None = None
        self._failed = False

    def _feed(self, line):
        if m := self._tol.match(line):
            tol = to_float(m.group(2))
            if m.group(1) == "tolerance":
                self.tolerances = Tolerances(tol, self.tolerances.optimality or tol)
            else:
                self.tolerances.feasibility = tol
            return None
        if m := self._dual_tol.match(line):
            self.tolerances.optimality = to_float(m.group(1))
            return None
        if self._header.match(line):
            # Columns are fixed-width and left-aligned: each runs to the next one's start.
            found = list(self._column.finditer(line))
            ends = [m.start() for m in found[1:]] + [None]
            self.columns = {
                m.group().lower(): slice(m.start(), end) for m, end in zip(found, ends, strict=True)
            }
            self.active = {"iter", "infeas", "statio"} <= self.columns.keys()
            return None
        if m := self._status.match(line):
            status = m.group(1)
            if status.lower() != "success":
                return Termination(self.name, False, status)
            self._optimization_status = status  # wait for the solution status
            return None
        if self._optimization_status and (m := self._solution.match(line)):
            self._optimization_status = None
            solution = m.group(1)
            return Termination(self.name, solution.lower() == "feasible kkt point", solution)
        if not self.active:
            return None
        cells = {name: line[where].strip() for name, where in self.columns.items()}
        if not cells["iter"].isdigit():
            return None

        def get(name):
            """A cell's value: NaN if it isn't a number, ``None`` if there is no such column."""
            return to_float(cells[name]) if name in cells else None

        feas, opt = get("infeas"), get("statio")
        # Uno prints "-" in place of values on the row where it switches phase.
        if math.isnan(feas) or math.isnan(opt):
            self._failed = not cells.get("status", "").startswith(":)")
            return None
        iteration = int(cells["iter"])
        if iteration == 0:
            self._failed = False
        failed, self._failed = self._failed, False
        step = get("steplength")
        trials = get("ls") if "ls" in cells else get("tr")
        return Iterate(
            self.name,
            iteration,
            feasibility=feas,
            optimality=opt,
            complementarity=get("compl"),
            objective=get("objective"),
            restoration=cells.get("phase", "").upper().startswith("FEAS"),
            step=None if step is None or math.isnan(step) else step,
            trials=None if trials is None or math.isnan(trials) else int(trials),
            quality=0.0 if failed else None,
        )


class SnoptParser(Parser):
    """SNOPT's major iteration log, from the print file, summary file or console.

    The values are found by column position under the ``Major``, ``Feasible``
    and ``Optimal`` header words, because SNOPT leaves cells blank (``Step`` on
    the first major iteration, ``Penalty`` until it is needed) and so a row's
    token count varies. A feasibility value in parentheses means it already
    satisfies the tolerance. Minor iteration logs have their own headers, which
    switch the parser off until the major header returns. ``Step`` rates each
    iteration.
    """

    name = "snopt"
    default_tolerances = Tolerances(1e-6, 2e-6)

    _info = re.compile(r"\bINFO\s+(\d+)\s+--\s*(.*?)\s*$")
    _exit = re.compile(r"\bEXIT\s+(\d+)\s+--\s*(.*?)\s*$")
    _feas_tol = re.compile(rf"Major feasibility tolerance\s+({_NUM})", re.IGNORECASE)
    _opt_tol = re.compile(rf"Major optimality tolerance\s+({_NUM})", re.IGNORECASE)
    _word = re.compile(r"\S+")

    def __init__(self):
        super().__init__()
        self.spans: dict[str, tuple[int, int]] = {}
        self._finished = False

    @staticmethod
    def _is_header(line: str) -> bool:
        words = line.split()
        return len(words) >= 3 and all(not w[0].isdigit() for w in words) and line[:1] == " "

    def _cell(self, line: str, name: str) -> str | None:
        lo, hi = self.spans[name]
        for m in self._word.finditer(line):
            if m.start() <= hi and m.end() >= lo:
                return m.group()
        return None

    def _feed(self, line):
        line = line.rstrip("\r\n")
        if m := self._feas_tol.search(line):
            self.tolerances.feasibility = to_float(m.group(1))
        if m := self._opt_tol.search(line):
            self.tolerances.optimality = to_float(m.group(1))
        if m := self._info.search(line):
            code = int(m.group(1))
            if not self._finished:
                self._finished = True
                return Termination(self.name, code in (1, 2), m.group(2))
            return None
        if m := self._exit.search(line):
            # EXIT 0 is followed by an INFO line that says whether it converged.
            if int(m.group(1)) != 0 and not self._finished:
                self._finished = True
                return Termination(self.name, False, m.group(2))
            return None
        if self._is_header(line):
            words = {m.group(): (m.start(), m.end()) for m in self._word.finditer(line)}
            if {"Major", "Feasible", "Optimal"} <= words.keys():
                self.spans = words
                self.active = True
                self._finished = False
            else:
                self.active = False
            return None
        if not self.active:
            return None
        major = self._cell(line, "Major")
        feas = self._cell(line, "Feasible")
        opt = self._cell(line, "Optimal")
        if not (major and major.isdigit() and feas and opt):
            return None
        feas_v, opt_v = to_float(feas), to_float(opt)
        if math.isnan(feas_v) or math.isnan(opt_v):
            return None
        merit = self._cell(line, "MeritFunction") if "MeritFunction" in self.spans else None
        step = self._cell(line, "Step") if "Step" in self.spans else None
        return Iterate(
            self.name,
            int(major),
            feasibility=feas_v,
            optimality=opt_v,
            objective=to_float(merit) if merit else None,
            step=to_float(step) if step else None,
        )


PARSERS: dict[str, type[Parser]] = {
    "ipopt": IpoptParser,
    "snopt": SnoptParser,
    "uno": UnoParser,
}


class AutoParser:
    """Tries every known parser and keeps the first one that recognizes a line."""

    name = "auto"

    def __init__(self):
        self.candidates = [p() for p in PARSERS.values()]
        self.chosen: Parser | None = None

    def feed(self, line: str) -> Iterate | Termination | None:
        """Parse one line, locking onto a solver once its output is recognized."""
        if self.chosen is not None:
            return self.chosen.feed(line)
        for p in self.candidates:
            event = p.feed(line)
            if p.active or event is not None:
                self.chosen = p
                return event
        return None


def make_parser(solver: str = "auto") -> Parser | AutoParser:
    """Return a parser for ``solver``: one of ``auto``, ``ipopt``, ``snopt``, ``uno``."""
    if solver == "auto":
        return AutoParser()
    try:
        return PARSERS[solver]()
    except KeyError:
        raise ValueError(
            f"unknown solver {solver!r}; choose auto or one of {list(PARSERS)}"
        ) from None
