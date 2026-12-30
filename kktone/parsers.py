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


class Parser:
    """Base class for solver output parsers."""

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
        return event

    def _feed(self, line: str) -> Iterate | Termination | None:
        raise NotImplementedError


class IpoptParser(Parser):
    """IPOPT's iteration log: ``iter objective inf_pr inf_du lg(mu) ...``.

    ``inf_pr`` is the feasibility measure and ``inf_du`` the optimality
    measure. A trailing ``r`` on the iteration number marks the restoration
    phase.
    """

    name = "ipopt"
    default_tolerances = Tolerances(1e-8, 1e-8)

    _header = re.compile(r"^\s*iter\s+objective\s+inf_pr\s+inf_du")
    # A negative objective fills the space after the ``r``: ``124r-9.5946287e-02``.
    _row = re.compile(rf"^\s*(\d+)(?:(r)\s*|\s+)({_NUM}|nan|inf)\s+(\S+)\s+(\S+)\s", re.IGNORECASE)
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
            return Iterate(
                self.name,
                int(m.group(1)),
                feasibility=to_float(m.group(4)),
                optimality=to_float(m.group(5)),
                objective=to_float(m.group(3)),
                restoration=bool(m.group(2)),
            )
        return None


class UnoParser(Parser):
    """Uno's iteration log: ``Iter Phase Objective Infeas Statio Compl ...``.

    Columns are located by name from the header, so presets that add or drop
    columns still parse. ``Infeas`` is feasibility, ``Statio`` optimality and
    ``Compl`` complementarity; phase ``FEAS`` is the feasibility restoration
    phase.

    Uno reports ``Optimization status: Success`` whenever its algorithm ended
    normally, including at an infeasible stationary point; whether the point
    solves the problem is on the ``Solution status`` line that follows. Only a
    feasible KKT point counts as success.
    """

    name = "uno"
    default_tolerances = Tolerances(1e-8, 1e-8)

    _header = re.compile(r"^\s*Iter\s+Phase\s+")
    _status = re.compile(r"^\s*Optimization status:\s*(.*?)\s*$")
    _solution = re.compile(r"^\s*Solution status:\s*(.*?)\s*$")
    _tol = re.compile(rf"^\s*(primal_tolerance|tolerance)\s*=\s*({_NUM})")
    _dual_tol = re.compile(rf"^\s*dual_tolerance\s*=\s*({_NUM})")

    def __init__(self):
        super().__init__()
        self.columns: dict[str, int] = {}
        self._optimization_status: str | None = None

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
            self.columns = {name.lower(): i for i, name in enumerate(line.split())}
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
        tokens = line.split()
        if not tokens or not tokens[0].isdigit():
            return None
        col = self.columns

        def get(name):
            i = col.get(name)
            return to_float(tokens[i]) if i is not None and i < len(tokens) else None

        feas, opt = get("infeas"), get("statio")
        # Uno prints "-" in place of values on the row where it switches phase.
        if feas is None or opt is None or math.isnan(feas) or math.isnan(opt):
            return None
        phase_i = col.get("phase")
        phase = tokens[phase_i] if phase_i is not None and phase_i < len(tokens) else ""
        return Iterate(
            self.name,
            int(tokens[0]),
            feasibility=feas,
            optimality=opt,
            complementarity=get("compl"),
            objective=get("objective"),
            restoration=phase.upper().startswith("FEAS"),
        )


class SnoptParser(Parser):
    """SNOPT's major iteration log, from the print file, summary file or console.

    The values are found by column position under the ``Major``, ``Feasible``
    and ``Optimal`` header words, because SNOPT leaves cells blank (``Step`` on
    the first major iteration, ``Penalty`` until it is needed) and so a row's
    token count varies. A feasibility value in parentheses means it already
    satisfies the tolerance. Minor iteration logs have their own headers, which
    switch the parser off until the major header returns.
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
        return Iterate(
            self.name,
            int(major),
            feasibility=feas_v,
            optimality=opt_v,
            objective=to_float(merit) if merit else None,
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
