"""Print the tables of Chapter 2 and of Appendix D.

    python reproduce/tables.py

Tables 2.1, 2.4 and 2.5 come from the saved results. The coefficients of the others are learned
again, from the same samples as the figures. coefficient_tables.py prints most of them in LaTeX.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings
import coefficient_tables
import ode_symmetry_study as ode
import tube_symmetry_study as tube_study
from lie_detector.null_space import null_space
from lie_detector.symmetries import SymmetryProblem

TITLES = {"oscillator": "Table 2.3. Stuart-Landau oscillator",
          "heat_1": "Table 2.6. Heat equation, family of solutions, degree 1",
          "heat_single": "Table D.1. Heat equation, one solution",
          "burgers_single": "Table D.1. Burgers' equation, one solution",
          "heat_3": "Table D.2. Heat equation, family of solutions, degree 3",
          "burgers_2": "Table D.3. Burgers' equation, family of solutions, degree 2"}


def normals():
    """Clean data with fixed settings, and noisy data with the best settings of each method."""
    print("Table 2.1. Mean angle error of the normals, in degrees")
    results = json.loads((settings.RESULTS / "normal_fields.json").read_text())
    print(f"{'':24}{'N=600':>8}{'2500':>8}{'4900':>8}" + "".join(f"{f'{k}% noise':>10}" for k in (1, 2, 3, 4)))
    for system, r in results.items():
        largest = r["convergence"][-1]
        for method in ("pca", "gmls", "projector", "eigenforms"):
            clean = [r[f"reference_{n}"][method]["mean"] for n in (600, 2500)]
            clean.append(largest[method] if method in ("pca", "gmls")
                         else largest[method][largest["sizes"].index(largest["matched"])])
            noisy = []
            for level in (0.01, 0.02, 0.03, 0.04):
                runs = [run[method] for run in r["noise"] if run["level"] == level]
                noisy.append(min(np.mean([run[key] for run in runs]) for key in runs[0]))
            print(f"{system:12}{method:12}" + "".join(f"{e:8.2f}" for e in clean)
                  + "".join(f"{e:10.2f}" for e in noisy))


def scalar_odes():
    print("\nTable 2.2. Coefficients for the two ODEs, with GMLS normals")
    columns = []
    for system in ("rotational", "bernoulli"):
        data = ode.Data(system, ode.SIDE, seed=0, derivative="polynomial")
        theta = null_space(SymmetryProblem(data.fields("thesis"), data.normals("gmls")))[1][:, 0]
        columns.append(theta / np.linalg.norm(theta))
    print(f"{'':16}{'rotational':>12}{'bernoulli':>12}")
    for label, *row in zip(ode.FIELDS["thesis"].labels, *columns):
        print(f"{label:16}" + "".join(f"{c:12.1e}" for c in row))


def tube():
    """The first sample, for the main wall and GMLS normals."""
    print("\nTable 2.4. Atom in a tube: recovered generators")
    record = next(r for r in json.loads((settings.RESULTS / "tube_symmetries.json").read_text())["walls"]
                  if r["m"] == tube_study.MAIN_WALL and r["normals"] == "gmls")
    print(f"{'':16}" + "".join(f"{name:>9}" for name in tube_study.KNOWN))
    for label, row in zip(tube_study.FIELDS.labels, record["recovered"]):
        if np.abs(row).max() > 0.01:
            print(f"{label:16}" + "".join(f"{c:9.3f}" for c in row))


def family():
    print("\nTable 2.5. Error of the symmetries of the PDEs, in degrees (median)")
    results = json.loads((settings.RESULTS / "pde_symmetries.json").read_text())["family"]
    for equation, records in results.items():
        for degree in (1, 2, 3):
            errors = [np.median(next(r["error"] for r in records if r["degree"] == degree
                                     and r["normals"] == method and r["derivatives"] == "estimated"))
                      for method in ("pca", "gmls")]
            print(f"{equation:10}degree {degree}   local PCA {errors[0]:6.2g}   GMLS {errors[1]:6.2g}")


def coefficients():
    """The combinations of the learned fields which are closest to the known generators."""
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(coefficient_tables.learn, TITLES))
    for title, (labels, _, _, recovered, angles) in zip(TITLES.values(), results):
        print(f"\n{title}: recovered generators")
        for (function, variable), row in zip(labels, recovered):
            if np.abs(row).max() > 0.01:
                print(f"{f'{function} d/d{variable}':16}" + "".join(f"{c:9.3f}" for c in row))
        print(f"{'angle (degrees)':16}" + "".join(f"{a:9.2g}" for a in angles))


if __name__ == "__main__":
    normals()
    scalar_odes()
    tube()
    family()
    coefficients()
