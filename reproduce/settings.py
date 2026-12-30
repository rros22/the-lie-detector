"""Folders, use of LaTeX and number of processes, for the scripts of this folder."""

import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
# run.py sets this variable to recompute the results without touching the saved ones.
RESULTS = Path(os.environ.get("REPRODUCE_RESULTS", HERE / "results"))
FIGURES = HERE / "figures"

# The figures of the thesis use LaTeX. Without it, matplotlib draws the formulas itself.
LATEX = bool(shutil.which("latex")) and os.environ.get("REPRODUCE_LATEX") != "0"
PERCENT = r"\%" if LATEX else "%"
FONT = "Computer Modern Roman" if LATEX else "DejaVu Serif"


def workers(default):
    """Number of processes. With little memory, set REPRODUCE_WORKERS to a smaller one."""
    return min(default, int(os.environ.get("REPRODUCE_WORKERS", default)))
