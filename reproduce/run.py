"""Reproduce the figures and results of Chapter 2 of the thesis.

    python reproduce/run.py figures            # draws all the figures from the saved results
    python reproduce/run.py compute            # repeats all the computations (about 25 minutes, and longer with LAMMPS)
    python reproduce/run.py compute odes     # only some of them
    python reproduce/run.py compare            # compares what you computed with the saved results
    python reproduce/run.py tables             # prints the tables

The saved results are in reproduce/results. "compute" does not change them: it writes to
reproduce/recomputed. The figures go to reproduce/figures. The README of this folder says which
script makes each figure and table.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from settings import FIGURES, HERE, LAMMPS

RECOMPUTED = HERE / "recomputed"
# Name: script and its arguments, and the file with its results.
COMPUTATIONS = {
    "normals": (["normal_field_study.py", "compute"], "normal_fields.json"),
    "odes": (["ode_symmetry_study.py", "compute"], "ode_symmetries.json"),
    "oscillator": (["oscillator_symmetry_study.py", "compute"], "oscillator_symmetries.json"),
    "pdes": (["pde_symmetry_study.py", "compute"], "pde_symmetries.json"),
    "tube": (["tube_symmetry_study.py", "compute"], "tube_symmetries.json"),
}
PLOTS = [["normal_field_study.py", "plot"], ["ode_symmetry_study.py", "plot"],
         ["oscillator_symmetry_study.py", "plot"], ["tube_symmetry_study.py", "plot"],
         ["pde_symmetry_study.py", "plot"]]


def run(*arguments, **variables):
    # One thread for each process, since the scripts already run several.
    environment = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **os.environ, **variables}
    subprocess.run([sys.executable, *arguments], cwd=HERE, env=environment, check=True)


def figures():
    FIGURES.mkdir(exist_ok=True)
    with ThreadPoolExecutor() as pool:                # each script is a process of its own
        list(pool.map(lambda script: run(*script), PLOTS))
    print("The figures are in", FIGURES)


def compute(names):
    RECOMPUTED.mkdir(exist_ok=True)
    if not names:
        names = [name for name in COMPUTATIONS if name != "tube" or LAMMPS]
        if not LAMMPS:
            print("LAMMPS was not found: the atom in a tube is left out (see the README)")
    for name in names:
        print("computing", name, flush=True)
        run(*COMPUTATIONS[name][0], REPRODUCE_RESULTS=str(RECOMPUTED))
    compare()


def compare():
    """The errors reported in the thesis, against those just computed."""
    print(f"\n{'results':14}{'errors':>8}{'median change':>15}{'95% below':>12}")
    for name, (_, file) in COMPUTATIONS.items():
        if (RECOMPUTED / file).exists():
            saved, new = (np.array(list(errors(json.loads((folder / file).read_text()))))
                          for folder in (HERE / "results", RECOMPUTED))
            if len(saved) != len(new):
                print(f"{name:14}the files have different contents ({len(saved)} and {len(new)} errors)")
                continue
            change = np.abs(new - saved) / np.maximum(np.maximum(np.abs(saved), np.abs(new)), 1e-300)
            print(f"{name:14}{len(saved):8d}{np.median(change):15.1e}{np.percentile(change, 95):12.1e}")
    print("Changes are relative. Errors close to rounding, such as 1e-6 degrees, can change a lot\n"
          "from one computer to another.")


def errors(data, inside=False):
    """All the numbers stored under a name that measures an error."""
    if isinstance(data, dict):
        for key, value in sorted(data.items()):          # the order in the file can differ
            yield from errors(value, inside or key in ("error", "normal_error", "mean", "pca", "gmls", "projector",
                                                      "eigenforms"))
    elif isinstance(data, list):
        for value in data:
            yield from errors(value, inside)
    elif inside and isinstance(data, (int, float)) and not isinstance(data, bool):
        yield data


if __name__ == "__main__":
    command, names = (sys.argv[1:] or [""])[0], sys.argv[2:]
    if command == "figures" and not names:
        figures()
    elif command == "compute" and set(names) <= set(COMPUTATIONS):
        compute(names)
    elif command == "compare" and not names:
        compare()
    elif command == "tables" and not names:
        run("tables.py")
    else:
        sys.exit(__doc__)
