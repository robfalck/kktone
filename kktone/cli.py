"""Command line: ``kktone``, ``kktone run``, ``kktone demo``.

::

    python my_opt.py | kktone            # listen to piped output
    kktone IPOPT.out                     # replay a finished log
    kktone --follow SNOPT_print.out      # listen to a log file as it is written
    kktone run -- python my_opt.py       # run a command and listen to it
    kktone demo uno                      # replay a bundled sample
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from importlib import resources

from .constants import BASE_FREQ, DEFAULT_PACE, DEFAULT_VOLUME, DEMO_SECONDS
from .mapping import CLICKS, Mapper, parse_voices
from .parsers import PARSERS, Iterate, Termination, make_parser
from .player import AudioUnavailable, LivePerformer, Performer, WavPerformer
from .synth import Synth

SOLVERS = ["auto", *PARSERS]


def samples() -> list[str]:
    """Names of the bundled logs: ``<solver>`` or ``<solver>-<variant>``."""
    files = resources.files("kktone.samples").iterdir()
    return sorted(f.name[: -len(".log")] for f in files if f.name.endswith(".log"))


def _add_sound_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--solver", choices=SOLVERS, default="auto", help="output format (default: detect it)"
    )
    p.add_argument("--wav", metavar="PATH", help="render to a WAV file instead of playing")
    p.add_argument(
        "--pace",
        type=float,
        default=None,
        metavar="S",
        help="least seconds each iteration sounds in a replay or WAV file "
        f"(default {DEFAULT_PACE:g}; "
        "demos stretch short logs); a running solver is always heard as it iterates",
    )
    p.add_argument("--feas-tol", type=float, help="feasibility tolerance (default: from solver)")
    p.add_argument("--opt-tol", type=float, help="optimality tolerance (default: from solver)")
    p.add_argument(
        "--base",
        type=float,
        default=BASE_FREQ,
        metavar="HZ",
        help="base pitch the voices are tuned from (default %(default)g)",
    )
    p.add_argument(
        "--volume", type=float, default=DEFAULT_VOLUME, help="0 to 1 (default %(default)g)"
    )
    p.add_argument(
        "--only",
        type=_voices,
        metavar="VOICES",
        help="play only these measures, comma-separated: feasibility (primal), "
        "optimality (dual), complementarity (compl); or 'clicks' for just the click on "
        "each iteration",
    )
    p.add_argument("--no-ticks", action="store_true", help="no blip on each iteration")
    p.add_argument(
        "--verbose", "-v", action="store_true", help="echo the solver's output to the terminal"
    )
    p.add_argument("--device", help="sounddevice output device name or index")


def _parse(p: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    args = p.parse_args(argv)
    if args.no_ticks and args.only == {CLICKS}:
        p.error("--only clicks with --no-ticks leaves nothing to play")
    return args


def _voices(text: str) -> frozenset[str]:
    try:
        return parse_voices(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def _performer(args, live: bool) -> Performer:
    mapper = Mapper(
        base_freq=args.base, feas_tol=args.feas_tol, opt_tol=args.opt_tol, voices=args.only
    )
    synth = Synth(volume=args.volume)
    pace = DEFAULT_PACE if args.pace is None else args.pace
    kwargs = dict(pace=pace, ticks=not args.no_ticks)
    if args.wav:
        return WavPerformer(mapper, synth, path=args.wav, **kwargs)
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    if live:
        kwargs["pace"] = 0.0  # never let the sound fall behind the solver
    return LivePerformer(mapper, synth, device=device, **kwargs)


def _perform(lines: Iterable[str], args, live: bool = False) -> int | None:
    """Feed lines to a parser and a performer.

    ``live`` says the lines come from a solver that may still be running, so
    each iteration is played as it arrives instead of at ``--pace``.
    Returns 0 if the solver reported success, 1 if it reported failure, 130 on
    Ctrl-C, and ``None`` if the output ended without a termination message.
    """
    parser = make_parser(args.solver)
    try:
        performer = _performer(args, live)
    except AudioUnavailable as err:
        print(f"kktone: {err}", file=sys.stderr)
        return 2
    status = None
    aborted = False
    try:
        for line in lines:
            if args.verbose:
                sys.stdout.write(line)
                sys.stdout.flush()
            event = parser.feed(line)
            if isinstance(event, Termination):
                status = 0 if event.success else 1
            performer.submit(event)
    except KeyboardInterrupt:
        status, aborted = 130, True
    finally:
        performer.close(abort=aborted)
    if performer.interrupted:
        status = 130
    if args.wav:
        print(f"kktone: wrote {args.wav}", file=sys.stderr)
    return status


def _is_regular_file(stream) -> bool:
    """Whether a stream is a file on disk, as in ``kktone < log``, not a pipe."""
    try:
        return stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
    except (AttributeError, OSError, ValueError):  # no underlying descriptor
        return False


def _follow(path: str, poll: float = 0.1) -> Iterator[str]:
    """Yield lines of a file as they are written, like ``tail -f`` from the start."""
    while not os.path.exists(path):
        time.sleep(poll)
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        buf = ""
        while True:
            chunk = f.readline()
            if not chunk:
                time.sleep(poll)
                continue
            buf += chunk
            if buf.endswith("\n"):
                yield buf
                buf = ""


def _read_until_done(lines: Iterator[str], parser_probe) -> Iterator[str]:
    """Stop following once the solver has printed its termination message."""
    for line in lines:
        yield line
        if parser_probe(line):
            return


class _Command:
    """Runs a command; iterating yields its merged stdout and stderr by line.

    On Linux and macOS the command gets a pseudo-terminal, so compiled solvers
    print line by line instead of in buffered chunks. On Windows it gets a pipe;
    Python children are made unbuffered, but a compiled solver that does not
    flush its output may still write in bursts. ``returncode`` is set once the
    output is exhausted.
    """

    def __init__(self, cmd: list[str]):
        self.cmd = cmd
        self.returncode: int | None = None

    def __iter__(self) -> Iterator[str]:
        # S603 below: this runs the command the user gave `kktone run`, as an
        # argument list with no shell, which is the point of `kktone run`.
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = None
        try:
            if os.name == "posix":
                import pty

                master, slave = pty.openpty()
                try:
                    proc = subprocess.Popen(  # noqa: S603
                        self.cmd, stdout=slave, stderr=slave, stdin=subprocess.DEVNULL, env=env
                    )
                finally:
                    os.close(slave)
                try:
                    yield from self._read_pty(master)
                finally:
                    os.close(master)
            else:
                proc = subprocess.Popen(  # noqa: S603
                    self.cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    text=True,
                    errors="replace",
                    bufsize=1,
                )
                # stdout=PIPE guarantees a stream; `or ()` only satisfies type checkers.
                yield from proc.stdout or ()
            self.returncode = proc.wait()
        finally:
            # Interrupted, or the consumer stopped early: don't leave the solver running.
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait()
            if proc is not None and proc.stdout is not None:
                proc.stdout.close()

    @staticmethod
    def _read_pty(master: int) -> Iterator[str]:
        buf = b""
        while True:
            try:
                data = os.read(master, 4096)
            except OSError:  # EIO once the child closes the terminal
                data = b""
            if not data:
                break
            buf += data
            *done, buf = buf.split(b"\n")
            for raw in done:
                yield raw.decode(errors="replace").rstrip("\r") + "\n"
        if buf:
            yield buf.decode(errors="replace")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if argv[:1] == ["demo"]:
        p = argparse.ArgumentParser(prog="kktone demo", description="Replay a bundled solver log.")
        p.add_argument("sample", choices=samples(), help="which bundled log to play")
        _add_sound_options(p)
        args = _parse(p, argv[1:])
        text = resources.files("kktone.samples").joinpath(f"{args.sample}.log").read_text()
        args.solver = args.sample.split("-")[0]
        lines = text.splitlines(keepends=True)
        if args.pace is None:
            parser = make_parser(args.solver)
            n = sum(isinstance(parser.feed(line), Iterate) for line in lines)
            args.pace = max(DEFAULT_PACE, DEMO_SECONDS / max(n, 1))
        return _perform(lines, args) or 0

    if argv[:1] == ["run"]:
        p = argparse.ArgumentParser(
            prog="kktone run",
            description="Run a command and listen to its output.",
            usage="kktone run [options] -- command [args ...]",
        )
        _add_sound_options(p)
        p.add_argument("command", nargs=argparse.REMAINDER)
        args = _parse(p, argv[1:])
        cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not cmd:
            p.error("give a command to run after --")
        command = _Command(cmd)
        try:
            status = _perform(command, args, live=True)
        except FileNotFoundError:
            print(f"kktone: command not found: {cmd[0]}", file=sys.stderr)
            return 127
        # Exit as the command did, so `kktone run` can stand in for it in scripts.
        if status == 130 or command.returncode is None:
            return status or 0
        return command.returncode

    p = argparse.ArgumentParser(
        prog="kktone",
        description="Listen to an optimizer converge. Pipe solver output in, or name a log file.",
        epilog="Subcommands: 'kktone run -- CMD' runs a command; 'kktone demo SAMPLE' "
        "replays a bundled log.",
    )
    p.add_argument("file", nargs="?", help="a solver log (default: standard input)")
    p.add_argument("--follow", "-f", action="store_true", help="keep reading FILE as it grows")
    _add_sound_options(p)
    args = _parse(p, argv)
    if args.follow and args.file is None:
        p.error("--follow needs a FILE")

    if args.file is None:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(errors="replace")
        return _perform(sys.stdin, args, live=not _is_regular_file(sys.stdin)) or 0
    if args.follow:
        probe = make_parser(args.solver)
        return (
            _perform(
                _read_until_done(
                    _follow(args.file), lambda line: isinstance(probe.feed(line), Termination)
                ),
                args,
                live=True,
            )
            or 0
        )
    with open(args.file, encoding="utf-8", errors="replace") as f:
        return _perform(f, args) or 0


if __name__ == "__main__":
    sys.exit(main())
