# Figures and tables of Chapter 2

    python reproduce/run.py figures            # all the figures, from the saved results
    python reproduce/run.py tables             # all the tables
    python reproduce/run.py compute            # repeats all the computations
    python reproduce/run.py compute odes       # only some: normals, odes, oscillator, pdes, tube
    python reproduce/run.py compare            # what you computed, against the saved results

The results of the thesis are in `results/`. `compute` does not change them: it writes to
`recomputed/`, and then compares the two. The figures are saved in `figures/`. They use LaTeX if
it is installed, and otherwise the fonts of matplotlib.

| Computation | Time (laptop with 11 cores, busy with other work) |
|---|---|
| `normals` | 4 minutes |
| `odes` | 8 minutes |
| `oscillator` | 6 minutes |
| `pdes` | 8 minutes |
| `tube` | The longest one, needs LAMMPS |

The largest samples need up to 2 GB for each process. If one is "terminated abruptly", the memory
was full: repeat that computation with fewer processes, `REPRODUCE_WORKERS=2 python reproduce/run.py
compute ...`.

`tube` simulates an atom inside a tube of fixed atoms with [LAMMPS](https://www.lammps.org), which is
not a Python package and has to be installed apart. The input is `tube.in`, and
`tube_symmetry_study.py` writes the initial positions, runs LAMMPS and reads its output. It uses the
pair style `lj/smooth/linear`, of the package EXTRA-PAIR. The program is looked for as `lmp_serial` or
`lmp`. If yours has another name, give its path: `LAMMPS=/path/to/lmp python reproduce/run.py compute
tube`. Without LAMMPS, `compute` leaves this example out. The figures and the tables do not need it.
The results of the thesis are from the version of 22 July 2025.

| Figure | File in `figures/` | Script |
|---|---|---|
| 2.10 | `local_pca_bernoulli` | `normal_field_study.py plot` |
| 2.11 | `bernoulli_eigenfunctions` | |
| 2.12 | `bernoulli_eigenforms` | |
| 2.13 | `bernoulli_normals` | |
| 2.14 | `normals_comparison` | |
| 2.15 | `normals_convergence` | |
| 2.16 | `normals_noise_best` | |
| 2.17 | `symmetries_learned` | `ode_symmetry_study.py plot` |
| 2.18 | `symmetries_convergence` | |
| 2.19 | `symmetries_basis` | |
| 2.20 | `symmetries_noise` | |
| 2.21 | `oscillator_learned` | `oscillator_symmetry_study.py plot` |
| 2.22 | `oscillator_convergence` | |
| 2.23 | `tube_trajectories` | `tube_symmetry_study.py plot` |
| 2.24 | `tube_symmetries` | |
| 2.25 | `pde_singular_values` | `pde_symmetry_study.py plot` |
| 2.26 | `pde_tangent_fields` | |
| 2.27 | `pde_dictionary` | |
| 2.28 | `pde_mappings` | |
| D.1 | `pde_convergence` | |

The scripts draw a few more that are not in the thesis. The other figures of the chapter are
drawings, not results, and are not here.

| Table | Contents | Source |
|---|---|---|
| 2.1 | Errors of the normals | `results/normal_fields.json` |
| 2.2 | Coefficients for the two ODEs | learned again by `tables.py` |
| 2.3 | Stuart-Landau oscillator | `coefficient_tables.py oscillator` |
| 2.4 | Atom in a tube | `tube_symmetry_study.py table`, from `results/tube_symmetries.json` |
| 2.5 | Errors for the PDEs | `results/pde_symmetries.json` |
| 2.6 | Heat equation, degree 1 | `coefficient_tables.py heat_1` |
| D.1 | One solution of each PDE | `coefficient_tables.py heat_single`, `burgers_single` |
| D.2 | Heat equation, degree 3 | `coefficient_tables.py heat_3` |
| D.3 | Burgers' equation, degree 2 | `coefficient_tables.py burgers_2` |

`tube_symmetry_study.py table` also prints the other numbers of that example. It and
`coefficient_tables.py` print LaTeX. The sign of a learned field is arbitrary, and so is the
basis when there are several.
