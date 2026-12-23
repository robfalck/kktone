"""Make an MP4 of a kktone demo: its convergence plot, a cursor, and its sound.

GitHub READMEs do not play audio, but they do play video, sound included.
This renders a demo's audio with kktone, draws the solver's feasibility and
optimality history with a cursor that follows the sound, and muxes the two.

matplotlib and ffmpeg are not kktone dependencies; run it in a throwaway
environment from the repository root:

    pixi exec --spec ffmpeg --spec matplotlib --spec numpy \
        -- python tools/readme_video.py uno docs/media/uno.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from importlib import resources
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from kktone.cli import DEFAULT_PACE, DEMO_SECONDS, main  # noqa: E402
from kktone.parsers import PARSERS, Iterate, Termination, make_parser  # noqa: E402

FPS = 30
COLORS = {"feasibility": "#4c9be8", "optimality": "#f0a64a", "complementarity": "#7bc47f"}


def history(sample: str) -> tuple[list[Iterate], Termination | None]:
    parser = make_parser(sample.split("-")[0])
    text = resources.files("kktone.samples").joinpath(f"{sample}.log").read_text()
    events = [e for line in text.splitlines(keepends=True) if (e := parser.feed(line))]
    its = [e for e in events if isinstance(e, Iterate)]
    terms = [e for e in events if isinstance(e, Termination)]
    return its, terms[0] if terms else None


def make_video(sample: str, out: Path) -> None:
    its, term = history(sample)
    # The same pace `kktone demo` picks when --pace is not given.
    pace = max(DEFAULT_PACE, DEMO_SECONDS / len(its))
    solver = sample.split("-")[0]
    tol = its[-1].tolerances
    default = PARSERS[solver].default_tolerances
    feas_tol = tol.feasibility or default.feasibility

    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "audio.wav"
        silent = Path(tmp) / "video.mp4"
        main(["demo", sample, "--wav", str(audio), "-q"])
        with wave.open(str(audio)) as w:
            duration = w.getnframes() / w.getframerate()

        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(8, 3.6), dpi=100)
        k = np.arange(len(its))
        series = {
            "feasibility": [i.feasibility for i in its],
            "optimality": [i.optimality for i in its],
        }
        if all(i.complementarity is not None for i in its):
            series["complementarity"] = [i.complementarity for i in its]
        for name, values in series.items():
            # A log axis has no zero: leave exact zeros out of the line.
            y = np.where(np.asarray(values) > 0, values, np.nan)
            ax.semilogy(k, y, color=COLORS[name], lw=1.6, label=name)
        ax.axhline(feas_tol, color="#888888", lw=0.8, ls="--")
        ax.text(len(its) - 1, feas_tol, " tolerance", color="#888888", va="bottom", ha="right")
        restoration = [i for i, it in enumerate(its) if it.restoration]
        if restoration:
            ax.axvspan(min(restoration) - 0.5, max(restoration) + 0.5, color="#a05cc8", alpha=0.18)
            ax.text(
                np.mean(restoration),
                ax.get_ylim()[1],
                "restoration",
                color="#c99be0",
                ha="center",
                va="top",
            )
        outcome = "success" if term and term.success else "failure"
        reason = term.message.split(". ")[0].rstrip(".") if term else ""
        detail = f": {reason.lower()}" if term and not term.success else ""
        ax.set_title(f"kktone demo {sample}  ({outcome}{detail})", fontsize=10, loc="left")
        ax.set_xlabel("iteration")
        ax.set_xlim(-0.5, len(its) - 0.5)
        ax.legend(loc="best", fontsize=8, frameon=False)
        cursor = ax.axvline(0, color="white", lw=1.0)
        fig.tight_layout()

        writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        with writer.saving(fig, str(silent), dpi=100):
            for frame in range(int(np.ceil(duration * FPS))):
                t = frame / FPS
                # Iteration j starts sounding at j * pace; afterwards the cadence plays.
                cursor.set_xdata([min(t / pace, len(its) - 1)])
                writer.grab_frame()
        plt.close(fig)

        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(silent),
                "-i",
                str(audio),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(out),
            ],
            check=True,
        )
    print(f"wrote {out} ({duration:.1f} s, {out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sample", help="a bundled demo, such as uno or ipopt-infeasible")
    p.add_argument("out", type=Path, help="the MP4 to write")
    args = p.parse_args()
    make_video(args.sample, args.out)
