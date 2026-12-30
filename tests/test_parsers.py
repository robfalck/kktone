from importlib import resources

import pytest

from kktone.cli import samples
from kktone.parsers import PARSERS, Iterate, Parser, Termination, make_parser, step_quality


def events(solver, text):
    p = make_parser(solver)
    out = [p.feed(line) for line in text.splitlines(keepends=True)]
    return [e for e in out if e is not None], p


def sample(name):
    return resources.files("kktone.samples").joinpath(f"{name}.log").read_text()


SAMPLES = samples()


def solver_of(sample_name):
    """Samples are named ``<solver>`` or ``<solver>-<variant>``."""
    return sample_name.split("-")[0]


def test_every_solver_has_a_sample():
    assert {solver_of(s) for s in SAMPLES} == set(PARSERS)


@pytest.mark.parametrize("name", SAMPLES)
@pytest.mark.parametrize("mode", ["explicit", "auto"])
def test_samples_parse_to_iterations_then_one_termination(name, mode):
    solver = solver_of(name)
    evs, _ = events(solver if mode == "explicit" else "auto", sample(name))
    its = [e for e in evs if isinstance(e, Iterate)]
    terms = [e for e in evs if isinstance(e, Termination)]
    assert len(its) >= 10
    assert all(e.solver == solver for e in its)
    assert len(terms) == 1 and isinstance(evs[-1], Termination)
    failing = "infeasible" in name
    assert terms[0].success is not failing
    if failing:
        assert any(e.restoration for e in its)
    else:
        # Converged at the end, far from it at the start.
        assert its[-1].feasibility < its[0].feasibility
        assert its[-1].optimality < its[0].optimality


@pytest.mark.parametrize(
    "parser_name, name",
    [(p, s) for p in PARSERS for s in SAMPLES if solver_of(s) != p],
)
def test_parsers_ignore_other_solvers_logs(parser_name, name):
    """No parser may claim a line of another solver's log.

    This is what keeps auto-detection safe as parsers are added: a new parser
    is run over every existing sample, and the existing parsers over its.
    """
    parser = make_parser(parser_name)
    claimed = [
        (number, line.rstrip())
        for number, line in enumerate(sample(name).splitlines(keepends=True), 1)
        if parser.feed(line) is not None or parser.active
    ]
    assert claimed == [], f"{parser_name} claimed lines of {name}.log: {claimed[:3]}"


IPOPT = """\
                                     tol = 1e-06                 yes
iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls
   0  1.3167155e+03 3.94e-02 4.16e-04   0.0 0.00e+00    -  0.00e+00 0.00e+00   0
  12r 1.3167155e+03 1.44e-06 6.09e-02  -6.0 8.20e-04    -  9.90e-01 1.00e+00h  1

EXIT: Maximum Number of Iterations Exceeded.
"""


def test_ipopt_restoration_tolerance_and_failure():
    evs, _ = events("ipopt", IPOPT)
    a, b, term = evs
    assert (a.iteration, a.feasibility, a.optimality, a.restoration) == (
        0,
        3.94e-02,
        4.16e-04,
        False,
    )
    assert (b.iteration, b.restoration) == (12, True)
    assert b.tolerances.feasibility == 1e-6
    assert not term.success


def test_ipopt_ignores_rows_before_header():
    evs, _ = events("ipopt", "   3  1.0e+00 1.0e+00 1.0e+00 0.0\n")
    assert evs == []


UNO = """\
 Iter    Phase  Objective    Infeas    Statio     Compl      Time     Status
 0       OPT    1.6000e+01   1.20e+01  1.643e+01  0.000e+00  0.00s    initial point
 1       FEAS   1.6250e+01   2.25e+00  2.907e+00  7.031e-01  0.00s    :) (h-type)

Optimization status:			Iteration limit
"""


def test_uno_columns_phase_and_failure():
    evs, _ = events("uno", UNO)
    a, b, term = evs
    assert (a.feasibility, a.optimality, a.complementarity) == (12.0, 16.43, 0.0)
    assert b.restoration and not a.restoration
    assert not term.success


SNOPT = """\
 Major feasibility tolerance  1.00000000E-05

   Itns Major Minors    Step   nCon Feasible  Optimal  MeritFunction     L+U BSwap     nS  condZHZ Penalty
     11     0     11              1  2.0E+00  2.0E-01  6.0408184E-01     180           12  2.3E+03         _  r
    138    29      5 3.1E-01     30 (2.0E-08) 3.5E-04 -1.5922900E+00     209           12  9.0E+03 1.2E+00 _

    Itn       QPobjective  ninf  Feasible
      5   1.0E+00  2.0E+00   3   4.0E+00

 SNOPTC EXIT  10 -- the problem appears to be infeasible
 SNOPTC INFO  13 -- nonlinear infeasibilities minimized
"""


def test_snopt_columns_parens_minor_log_and_failure():
    evs, _ = events("snopt", SNOPT)
    a, b, term = evs
    assert (a.iteration, a.feasibility, a.optimality) == (0, 2.0, 0.2)
    assert (b.iteration, b.feasibility, b.optimality) == (29, 2.0e-8, 3.5e-4)
    assert b.tolerances.feasibility == 1e-5
    assert not term.success and "infeasible" in term.message


def test_unknown_solver():
    with pytest.raises(ValueError):
        make_parser("knitro")


@pytest.mark.parametrize(
    "solution, success",
    [("Feasible KKT point", True), ("Infeasible stationary point", False)],
)
def test_uno_success_needs_a_feasible_kkt_point(solution, success):
    text = UNO.replace("Optimization status:\t\t\tIteration limit\n", "")
    text += f"Optimization status:\t\t\tSuccess\nSolution status:\t\t\t{solution}\n"
    *_, term = events("uno", text)[0]
    assert term.success is success and term.message == solution


def test_uno_skips_the_placeholder_row_at_a_phase_switch():
    text = UNO.replace(
        " 1       FEAS",
        " 7       OPT    1.9600e+01   -         -          -          0.02s    small step\n 1       FEAS",
    )
    its = [e for e in events("uno", text)[0] if isinstance(e, Iterate)]
    assert [i.iteration for i in its] == [0, 1]


def test_ipopt_restoration_row_with_a_negative_objective():
    # The minus sign takes the space after the "r". From CUTEst problem A2NSDSSL.
    p = make_parser("ipopt")
    p.feed("iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls\n")
    e = p.feed(" 124r-9.5946287e-02 3.64e-09 1.00e+03  -8.4 0.00e+00  -9.5 0.00e+00 0.00e+00R  1\n")
    assert e.iteration == 124 and e.restoration
    assert (e.objective, e.feasibility, e.optimality) == (-9.5946287e-02, 3.64e-09, 1.00e3)


def test_step_quality():
    assert step_quality() is None
    assert step_quality(step=1.0, trials=1) == 1.0
    assert step_quality(step=1e-2) == pytest.approx(0.5)
    assert step_quality(step=0.0) == 0.0
    # Each extra trial costs as much as halving the step, and the worse one counts.
    assert step_quality(trials=2) == pytest.approx(step_quality(step=0.5))
    assert step_quality(step=0.22, trials=22) == 0.0


@pytest.mark.parametrize(
    "row, step, trials",
    [
        ("   0  4.9e-01 6.35e+02 6.25e-01  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0", None, None),
        ("  40  1.6e+01 4.74e-10 1.41e-03  -3.8 4.22e-01  -2.5 1.00e+00 1.00e+00f  1", 1.0, 1),
        ("  60  4.7e+01 2.33e-10 1.19e+06  -5.7 8.36e+02    -  2.92e-04 8.40e-14f 32", 8.4e-14, 32),
        (" 124r-9.5e-02 3.64e-09 1.00e+03  -8.4 0.00e+00  -9.5 0.00e+00 0.00e+00R  1", 0.0, 1),
        (" 148 -2.1e-01 9.20e-09 2.25e+04  -8.6 4.40e+01 -10.0 9.97e-01 1.00e+00h  1", 1.0, 1),
    ],
)
def test_ipopt_step_and_trials(row, step, trials):
    p = make_parser("ipopt")
    p.feed("iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls\n")
    e = p.feed(row + "\n")
    assert (e.step, e.trials) == (step, trials)
    assert e.quality == step_quality(step, trials)


def test_real_logs_rate_their_iterations():
    for name, rated in (("ipopt", True), ("snopt", True), ("uno", True)):
        its = [e for e in events(name, sample(name))[0] if isinstance(e, Iterate)]
        assert all((e.quality is not None) == rated for e in its[1:]), name


# Real rows from Uno 2.9.3 with print_extended_statistics on. "Prim reg" and
# "Dual reg" hold a space, so the columns can only be told apart by position.
UNO_LS = """\
 Iter    LS     Barrier   Steplength  Phase  Prim reg   Dual reg   IR     ||Step||   Objective    Infeas    Statio     Compl      Time     Status
 0       -      -         -           OPT    -          -          -      -          2.2995e+02   4.20e+01  8.046e+00  3.754e+02  0.00s    initial point
 6       1      1.00e-01  1.00e+00    OPT    0.00e+00   0.00e+00   0      2.03e-04   1.9600e+02   2.40e+01  2.750e+02  6.052e-04  0.00s    :) (h-type)
 7       2      1.00e-01  5.00e-01    OPT    0.00e+00   0.00e+00   0      1.33e-06   1.9600e+02   -         -          -          0.00s    small step length
 7       1      2.40e+01  1.00e+00    FEAS   0.00e+00   0.00e+00   1      2.40e-02   1.9950e+02   2.48e+01  1.853e+00  6.566e+00  0.00s    :) (f-type)
 8       1      1.92e-01  1.00e+00    FEAS   0.00e+00   0.00e+00   0      2.38e-02   1.9603e+02   2.40e+01  1.816e-02  6.583e-02  0.00s    :) (h-type)
"""
UNO_TR = """\
 Iter    TR     Radius    Phase  Funnel    ||Step||   Objective    Infeas    Statio     Compl      Time     Status
 0       -      1.00e+01  OPT    6.30e+01  -          2.2900e+02   4.20e+01  9.415e+01  0.000e+00  0.00s    initial point
 1       1      1.00e+01  OPT    1.00e+00  -          -            -         -          -          0.00s    infeasible
 1       3      5.00e-01  FEAS   1.00e+00  5.00e-01   2.1250e+02   3.25e+01  1.273e+01  0.000e+00  0.00s    :) (f-type)
 2       2      1.00e+00  FEAS   1.00e+00  5.00e-01   1.9600e+02   2.40e+01  0.000e+00  0.000e+00  0.00s    :) (f-type)
"""


def test_uno_extended_statistics_line_search():
    first, clean, recovery, after = events("auto", UNO_LS)[0]
    assert (clean.feasibility, clean.optimality, clean.complementarity) == (24.0, 275.0, 6.052e-4)
    assert (clean.objective, clean.step, clean.trials) == (196.0, 1.0, 1)
    assert first.quality is None and first.step is None and first.trials is None
    assert clean.quality == 1.0 and after.quality == 1.0
    # The small step length that sent it into restoration.
    assert recovery.restoration and recovery.quality == 0.0


def test_uno_extended_statistics_trust_region():
    _, recovery, second = events("auto", UNO_TR)[0]
    assert (recovery.feasibility, recovery.optimality) == (32.5, 12.73)
    assert recovery.quality == 0.0
    assert second.trials == 2 and second.quality == step_quality(trials=2)


def test_a_parser_can_define_its_own_quality():
    class Ratio(Parser):
        def _feed(self, line):
            self.ratio = float(line)
            return Iterate("ratio", 0, 1.0, 1.0, step=1.0)

        def quality(self, it):
            return min(1.0, max(0.0, self.ratio))

    assert Ratio().feed("0.25").quality == 0.25
