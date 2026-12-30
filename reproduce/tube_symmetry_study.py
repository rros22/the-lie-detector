"""Approximate symmetries of an atom inside a tube of fixed atoms, simulated with LAMMPS.

    export OPENBLAS_NUM_THREADS=1                          # one thread per process
    python reproduce/tube_symmetry_study.py compute    # saves the results (needs LAMMPS)
    python reproduce/tube_symmetry_study.py plot       # draws the figures
    python reproduce/tube_symmetry_study.py gallery    # only the trajectories to draw
    python reproduce/tube_symmetry_study.py table      # prints the results and coefficients

"compute" can be followed by the names of some EXPERIMENTS, to repeat only those. The input of
LAMMPS is tube.in, which needs its package EXTRA-PAIR. If the program is not found, give its path
in the variable LAMMPS.

The wall is a triangular lattice rolled into a cylinder, with M atoms in each ring. The
equations of motion are a = F(x, y, z), with F the sum of the forces of the wall atoms. They
form a manifold of dimension 7 in the jet space (t, x, y, z, v_x, v_y, v_z, a_x, a_y, a_z),
with three normals at each point. For a smooth wall the affine dictionary contains five
symmetries, those of KNOWN.

With M = SMOOTH the atoms of the wall are spread evenly over the cylinder. The sum becomes an
integral, the force is radial, and the five symmetries are exact.

The force is assumed to depend only on the position. The normals then have no components
along t and the velocities, and are estimated from (x, y, z, a_x, a_y, a_z) alone. The
translation in time follows from this assumption, and is not a result.
"""

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline

import settings
from lie_detector.derivatives import derivatives_along_curves
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals, pca_normals
from lie_detector.null_space import closest, field_angle, null_space
from lie_detector.symmetries import SymmetryProblem

RESULTS = settings.RESULTS / "tube_symmetries.json"

# Lennard-Jones units: length sigma, and mass of the mobile atom equal to one.
RADIUS, LENGTH = 3.0, 7.0                 # of the tube; it is periodic, and LENGTH approximate
WALLS = (19, 22, 25, 28, 32, 38)          # atoms in each ring: spacings from 0.99 to 0.50
MAIN_WALL = 22
SMOOTH = 0                                # the continuum limit, a wall without atoms
CUTOFF = 7.0
STEP, N_STEPS, EVERY = 0.005, 200, 2      # trajectories of length 1, saved each 0.01
SPEED, START = 0.7, 1.9                   # initial velocities (deviation) and largest radius
N_TRACERS, N_RUNS, N_TIMES = 1200, 18, 4  # trajectories per run, runs, times per trajectory
R_MAX = 1.6
N_SAMPLES = 6
PCA_NEIGHBOURS = 20
GMLS = {"n_neighbours": 100, "degree": 4}

T, X, Y, Z = sp.symbols("t x y z")
JET = JetSpace("t", "x y z", 2)
FIELDS = JET.dictionary(monomials([T, X, Y, Z], 1))
POSITION, VELOCITY, ACCELERATION = slice(1, 4), slice(4, 7), slice(7, 10)
FLAT = np.r_[POSITION, ACCELERATION]
KNOWN = {
    "X_t": {"1 d/dt": 1},
    "X_{xy}": {"y d/dx": -1, "x d/dy": 1},
    "X_z": {"1 d/dz": 1},
    "X_{tz}": {"t d/dz": 1},
    "X_{zz}": {"z d/dz": 1},
}
REFERENCE = np.array([[generator.get(label, 0) for generator in KNOWN.values()]
                      for label in FIELDS.labels], dtype=float)
N_SYMMETRIES = len(KNOWN)


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------

def spacing(m):
    return 2 * np.pi * RADIUS / m


def tube(m):
    """Atoms of the wall, and the length of the tube: a whole number of periods."""
    if m == SMOOTH:
        return np.empty((0, 3)), LENGTH
    height = spacing(m) * np.sqrt(3) / 2
    n_rings = 2 * round(LENGTH / (2 * height))
    ring, i = np.divmod(np.arange(m * n_rings), m)
    angle = 2 * np.pi * (i + 0.5 * (ring % 2)) / m
    wall = np.column_stack([RADIUS * np.cos(angle), RADIUS * np.sin(angle), ring * height])
    return wall, n_rings * height


def depth(m):
    """Lennard-Jones energy, such that the mean force of the wall is the same for all m."""
    return spacing(m)**2


def initial(length, seed, run):
    """Random positions and velocities of the mobile atoms."""
    rng = np.random.default_rng([seed, run])
    r = START * np.sqrt(rng.uniform(0, 1, N_TRACERS))
    a = rng.uniform(0, 2 * np.pi, N_TRACERS)
    start = np.column_stack([r * np.cos(a), r * np.sin(a), rng.uniform(0, length, N_TRACERS)])
    return start, rng.normal(0, SPEED, start.shape)


@lru_cache(maxsize=None)
def smooth_force(cutoff=CUTOFF):
    """Radial force f(r) of the smooth wall, as a spline.

    The number of atoms per unit area is 2 / (sqrt(3) spacing^2), and the energy of each of
    them is proportional to spacing^2, so that their product does not depend on the wall.
    """
    r = np.linspace(0, 2.6, 2601)[:, None, None]
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)[:, None]
    nodes, weights = np.polynomial.legendre.leggauss(80)
    across = r - RADIUS * np.cos(angle)
    flat = np.sqrt(across**2 + (RADIUS * np.sin(angle))**2)
    top = np.sqrt(cutoff**2 - flat**2)                      # the cutoff sphere ends at z = top
    d = np.sqrt(flat**2 + (top * (nodes + 1) / 2)**2)
    g = 24 * (2 * d**-13 - d**-7) - 24 * (2 * cutoff**-13 - cutoff**-7)
    ring = np.sum(g * across / d * weights * top, axis=2)   # both halves in z
    f = 2 / np.sqrt(3) * RADIUS * ring.sum(axis=1) * 2 * np.pi / len(angle)
    return CubicSpline(r[:, 0, 0], f)


def simulate_smooth(length, seed, run, cutoff=CUTOFF, step=STEP, duration=STEP * N_STEPS):
    """The same as simulate, with the same integration scheme as LAMMPS (velocity Verlet)."""
    x, v = initial(length, seed, run)
    f, every = smooth_force(cutoff), EVERY * round(STEP / step)

    def force(x):
        r = np.maximum(np.hypot(x[:, 0], x[:, 1]), 1e-12)
        return np.column_stack([x[:, :2] * (f(r) / r)[:, None], 0 * r])

    a = force(x)
    frames = [np.hstack([x, a, v])]
    for k in range(1, round(duration / step) + 1):
        v = v + step / 2 * a
        x = x + step * v
        a = force(x)
        v = v + step / 2 * a
        if k % every == 0:
            frames.append(np.hstack([x, a, v]))
    return np.array(frames).transpose(1, 0, 2)


@lru_cache(maxsize=N_RUNS)
def simulate(m, seed, run, cutoff=CUTOFF, step=STEP, duration=STEP * N_STEPS):
    """One run. Returns arrays (N_TRACERS, frames, 9) with the positions, forces, velocities."""
    wall, length = tube(m)
    if m == SMOOTH:
        return simulate_smooth(length, seed, run, cutoff, step, duration)
    start, velocity = initial(length, seed, run)
    atoms = np.vstack([start, wall])
    velocities = np.vstack([velocity, 0 * wall])
    kinds = [1] * N_TRACERS + [2] * len(wall)
    refine = round(STEP / step)

    def rows(kinds, values):
        return "".join(f"{i + 1} {kind}{' '.join(f'{v:.16g}' for v in row)}\n"
                       for i, (kind, row) in enumerate(zip(kinds, values)))

    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "data").write_text(
            f"tube\n\n{len(atoms)} atoms\n2 atom types\n\n-10 10 xlo xhi\n-10 10 ylo yhi\n"
            f"0 {length:.16g} zlo zhi\n\nMasses\n\n1 1.0\n2 1.0\n\n"
            f"Atoms # atomic\n\n{rows([f'{k} ' for k in kinds], atoms)}\n"
            f"Velocities\n\n{rows([''] * len(atoms), velocities)}")
        variables = {"folder": folder, "epsilon": depth(m), "cutoff": cutoff, "step": step,
                     "steps": round(duration / step), "every": EVERY * refine}
        command = [settings.LAMMPS, "-in", settings.HERE / "tube.in", "-log", "none"]
        for name, value in variables.items():
            command += ["-var", name, str(value)]
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(process.stdout[-1000:])
        lines = Path(folder, "dump").read_text().splitlines()
    block = N_TRACERS + 9                 # nine lines of header in each frame
    frames = [[row.split()[1:] for row in lines[k + 9:k + block]]
              for k in range(0, len(lines), block)]
    return np.array(frames, dtype=float).transpose(1, 0, 2)


def force_and_jacobian(positions, m, cutoff=CUTOFF):
    """The sum over the wall, for the exact normals and to check the simulation."""
    if m == SMOOTH:
        r = np.maximum(np.hypot(positions[:, 0], positions[:, 1]), 1e-12)
        f, slope = smooth_force(cutoff)(r), smooth_force(cutoff)(r, 1)
        e = np.column_stack([positions[:, :2] / r[:, None], 0 * r])
        radial = np.einsum("ij,ik->ijk", e, e)
        around = np.diag([1.0, 1.0, 0.0]) - radial
        return f[:, None] * e, slope[:, None, None] * radial + (f / r)[:, None, None] * around
    wall, length = tube(m)
    images = int(np.ceil(cutoff / length)) + 1
    wall = np.vstack([wall + [0, 0, k * length] for k in range(-images, images + 1)])
    f = lambda r: 24 * depth(m) * (2 * r**-13 - r**-7)
    df = lambda r: 24 * depth(m) * (-26 * r**-14 + 7 * r**-8)
    force, jacobian = [], []
    for block in np.array_split(positions, len(positions) // 400 + 1):
        offsets = block[:, None] - wall
        r = np.linalg.norm(offsets, axis=2)
        inside = r < cutoff
        g, dg = inside * (f(r) - f(cutoff)), inside * df(r)
        e = offsets / r[..., None]
        force.append(np.einsum("ij,ijk->ik", g, e))
        jacobian.append(np.einsum("ij,ijk,ijl->ikl", dg - g / r, e, e, optimize=True)
                        + np.sum(g / r, axis=1)[:, None, None] * np.eye(3))
    return np.concatenate(force), np.concatenate(jacobian)


# ----------------------------------------------------------------------------
# Data and learning
# ----------------------------------------------------------------------------

class Data:
    """Samples of many trajectories at a few random times, closer to the axis than r_max.

    ``derivative`` is None for the forces given by the simulation. A tuple (interval, window,
    degree) estimates the accelerations from the positions, saved with that interval.
    """

    def __init__(self, m, seed, r_max=R_MAX, cutoff=CUTOFF, step=STEP, n_runs=N_RUNS,
                 n_times=N_TIMES, derivative=None):
        self.m, self.cutoff = m, cutoff
        length = tube(m)[1]
        points, forces = [], []
        for run in range(n_runs):
            curves = simulate(m, seed, run, cutoff, step)
            stride = round(derivative[0] / (STEP * EVERY)) if derivative else 1
            curves = curves[:, ::stride]
            t = np.broadcast_to(np.arange(curves.shape[1]) * STEP * EVERY * stride, curves.shape[:2])
            samples = np.concatenate([t[..., None], curves[..., :3], curves[..., 6:],
                                      curves[..., 3:6]], axis=2)
            if derivative:                    # the times are the same for all the curves
                for target, source in ((VELOCITY, POSITION), (ACCELERATION, VELOCITY)):
                    samples[..., target] = np.stack(
                        [derivatives_along_curves(t[:1], samples[..., c], *derivative[1:])
                         for c in range(source.start, source.stop)], axis=2)
            rng = np.random.default_rng([seed, run, 1])
            k = np.argsort(rng.uniform(size=curves.shape[:2]), axis=1)[:, :n_times]
            points.append(np.take_along_axis(samples, k[..., None], axis=1).reshape(-1, 10))
            forces.append(np.take_along_axis(curves[..., 3:6], k[..., None], axis=1).reshape(-1, 3))
        self.points, forces = np.concatenate(points), np.concatenate(forces)
        self.points[:, 3] %= length
        self.cut(r_max, forces)

    def cut(self, r_max, forces=None):
        """Leave out the points near the wall."""
        forces = self.forces if forces is None else forces
        keep = np.hypot(self.points[:, 1], self.points[:, 2]) < r_max
        self.points, self.forces = self.points[keep], forces[keep]
        exact, self.jacobian = force_and_jacobian(self.points[:, POSITION], self.m, self.cutoff)
        self.force_check = np.abs(exact - self.forces).max()
        return self.rescale((POSITION, VELOCITY, ACCELERATION))

    def rescale(self, vectors):
        """Divide each coordinate by its range, or by a common one in the given vectors.

        The components of a vector have the same units, and an axial force divided by its
        own tiny range would be as large as the others. The common range is that of x or y.
        """
        self.size = np.ptp(self.points, axis=0)
        for vector in vectors:
            self.size[vector] = self.size[vector][:2].max()
        self.fields = FIELDS(self.points) / self.size[:, None]
        gradients = np.zeros((len(self.points), 3, 10))
        gradients[:, :, POSITION], gradients[:, :, ACCELERATION] = -self.jacobian, np.eye(3)
        self.exact_normals = np.linalg.svd(gradients * self.size, full_matrices=False)[2]
        return self

    def normals(self, method, **settings):
        if method == "exact":
            return self.exact_normals
        cube = (self.points / self.size)[:, FLAT]
        normals = np.zeros((len(cube), 3, 10))
        normals[:, :, FLAT] = (pca_normals(cube, 3, PCA_NEIGHBOURS) if method == "pca"
                               else gmls_normals(cube, 3, **(settings or GMLS)))
        return normals

    def record(self, method, **settings):
        """Singular values, coefficients and errors in degrees."""
        normals = self.normals(method, **settings)
        sigma, theta = null_space(SymmetryProblem(self.fields, normals))
        cosine = np.linalg.svd(normals @ self.exact_normals.transpose(0, 2, 1))[1][:, -1]
        theta = theta[:, :N_SYMMETRIES] / np.linalg.norm(theta[:, :N_SYMMETRIES], axis=0)
        recovered, angles = closest(theta, REFERENCE, self.fields[:, :4])
        return {"m": self.m, "normals": method, "n": len(self.points),
                "sigma": sigma.tolist(),
                "error": field_angle(theta, REFERENCE, self.fields[:, :4]),
                "normal_error": float(np.degrees(np.arccos(np.clip(cosine, 0, 1))).mean()),
                "theta": theta.tolist(), "recovered": recovered.tolist(),
                "angles": angles.tolist(), "force_check": float(self.force_check)}


# ----------------------------------------------------------------------------
# Experiments. Each returns a list of records for one random sample and one setting.
# ----------------------------------------------------------------------------

def walls(seed, m):
    """From a sparse to a dense wall."""
    data = Data(m, seed)
    return [data.record(method) for method in ("exact", "pca", "gmls")]


def points(seed, n_runs):
    """More trajectories, for the main wall."""
    data = Data(MAIN_WALL, seed, n_runs=n_runs)
    return [{**data.record(method), "n_runs": n_runs} for method in ("exact", "pca", "gmls")]


def radius(seed, part):
    """How far from the axis the points are. The same simulations for all of them."""
    data = Data(MAIN_WALL, seed, r_max=2.0)
    return [{**data.cut(r_max).record(method), "r_max": r_max}
            for r_max in (2.0, 1.8, 1.6, 1.4, 1.2) for method in ("exact", "gmls")]


def scaling(seed, part):
    """One range for each vector, or one for each component as in the rest of the chapter."""
    data = Data(MAIN_WALL, seed)
    options = {"vectors": (POSITION, VELOCITY, ACCELERATION),
               "positions apart": (VELOCITY, ACCELERATION), "all apart": ()}
    return [{**data.rescale(vectors).record(method), "scaling": name}
            for name, vectors in options.items() for method in ("exact", "pca", "gmls")]


def derivatives(seed, part):
    """Accelerations estimated from the positions, saved at some interval."""
    records = []
    for interval, (name, settings) in product(
            (0.01, 0.02, 0.05, 0.1), (("polynomial", (9, 6)), ("central", (3, 2)))):
        data = Data(MAIN_WALL, seed, derivative=(interval, *settings))
        size = np.ptp(data.forces, axis=0).max()
        error = np.sqrt(np.mean((data.points[:, ACCELERATION] - data.forces)**2)) / size
        records.append({**data.record("gmls"), "derivative": name, "interval": interval,
                        "acceleration_error": float(error)})
    return records


def cutoffs(seed, setting):
    """Exact singular values for other cutoffs of the potential."""
    m, cutoff = setting
    return [{**Data(m, seed, cutoff=cutoff, n_runs=2).record("exact"), "cutoff": cutoff}]


def time_step(seed, step):
    data = Data(MAIN_WALL, seed, step=step)
    return [{**data.record(method), "step": step} for method in ("exact", "gmls")]


def smooth(seed, part):
    """The continuum limit. All that is left in the singular values is the error of the normals."""
    data = Data(SMOOTH, seed)
    return [data.record(method) for method in ("exact", "pca", "gmls")]


def separation(seed, m, duration=4.0):
    """Distance between two atoms with the same start, one in the tube of atoms and one in the smooth one."""
    length = tube(m)[1]
    atoms = simulate(m, seed, 0, duration=duration)[..., :3]
    continuum = simulate_smooth(length, seed, 0, duration=duration)[..., :3]
    distance = np.linalg.norm(atoms - continuum, axis=2)
    r = np.hypot(atoms[..., 0], atoms[..., 1])
    starts = r[:, 0] < R_MAX
    left = np.where((r > R_MAX).any(axis=1), np.argmax(r > R_MAX, axis=1), r.shape[1] - 1)
    return [{"m": m, "median_distance": np.median(distance, axis=0)[::10].tolist(),
             "distance_when_leaving": float(np.median(distance[np.arange(len(r)), left][starts]))}]


EXPERIMENTS = {
    "walls": (walls, WALLS),
    "points": (points, (2, 5, 40)),       # and N_RUNS, which is in "walls"
    "radius": (radius, (None,)),
    "scaling": (scaling, (None,)),
    "derivatives": (derivatives, (None,)),
    "cutoffs": (cutoffs, tuple(product(WALLS[1::2], (5.0, 7.0, 9.0)))),
    "time_step": (time_step, (STEP / 2,)),
    "smooth": (smooth, (None,)),
    "separation": (separation, WALLS),
}
KEEP_ALL = ("sigma", "error", "normal_error", "acceleration_error", "angles", "n",
            "median_distance", "distance_when_leaving")


def merge(samples):
    """Collect the results of all the samples. The coefficients are those of the first one."""
    merged = []
    for records in zip(*samples):
        record = dict(records[0])
        for key in KEEP_ALL:
            if key in record:
                record[key] = [r[key] for r in records]
        if "force_check" in record:
            record["force_check"] = max(r["force_check"] for r in records)
        merged.append(record)
    return merged


def trajectories():
    """A few long trajectories for the figure, which start near the axis."""
    curves = simulate(MAIN_WALL, 0, 0)[..., :3]
    radius = np.hypot(curves[..., 0], curves[..., 1]).max(axis=1)
    inside = (curves[..., 2].min(axis=1) > 0.5) & (curves[..., 2].max(axis=1) < LENGTH - 0.5)
    path = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(axis=1)
    chosen = np.argsort(-path * inside * (radius < R_MAX))[:4]
    return curves[chosen].tolist()


def gallery(duration=4.0):
    """One long trajectory of each kind of motion, for the drawing of the tube.

    Returns them, and those with the same start in the smooth tube.

    They come from an extra run, longer than those of the study, and are not used in it.
    Only those which stay in one period of the tube are considered.
    """
    curves = simulate(MAIN_WALL, 0, 1000, duration=duration)[..., :3]
    x, y, z = np.moveaxis(curves, 2, 0)
    r = np.hypot(x, y)
    turns = np.abs(np.diff(np.unwrap(np.arctan2(y, x), axis=1)).sum(axis=1)) / (2 * np.pi)
    travelled = np.abs(z[:, -1] - z[:, 0])
    length = tube(MAIN_WALL)[1]
    fits = (z.min(axis=1) > 0.3) & (z.max(axis=1) < length - 0.3)
    # The closest approach to the axis between the first and the last time at the wall.
    before = np.maximum.accumulate(r > 2, axis=1)
    after = np.maximum.accumulate((r > 2)[:, ::-1], axis=1)[:, ::-1]
    between = np.where(before & after, r, np.inf).min(axis=1)
    kinds = {                                                  # condition, and what to maximise
        "crosses": (between < 0.4, travelled),
        "winds": (r.min(axis=1) > 1.2, turns),
        "slides": ((r.min(axis=1) > 1.5) & (turns < 0.15), travelled),
        "lingers": (r[:, 0] < 0.8, np.argmax(r > R_MAX, axis=1)),
    }
    continuum = simulate_smooth(length, 0, 1000, duration=duration)[..., :3]
    chosen, twins = {}, {}
    for name, (condition, score) in kinds.items():
        k = int(np.argmax(np.where(condition & fits, score, -1)))
        chosen[name], twins[name] = curves[k, ::2].tolist(), continuum[k, ::2].tolist()
        print(f"{name}: {np.sum(condition & fits)} candidates, r from {r[k].min():.2f} to "
              f"{r[k].max():.2f}, {turns[k]:.2f} turns, {travelled[k]:.2f} along the axis, "
              f"leaves r < {R_MAX} at t = {np.argmax(r[k] > R_MAX) * STEP * EVERY:.2f}")
    return {"gallery": chosen, "gallery_smooth": twins}


def compute(names):
    if settings.LAMMPS is None:
        sys.exit("LAMMPS was not found. Install it, or give its path in the variable LAMMPS")
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    with ProcessPoolExecutor(settings.workers(9)) as pool:
        jobs = {name: [[pool.submit(EXPERIMENTS[name][0], seed, value) for seed in range(N_SAMPLES)]
                       for value in EXPERIMENTS[name][1]] for name in names}
        for name, values in jobs.items():
            results[name] = [record for runs in values
                             for record in merge([run.result() for run in runs])]
            RESULTS.write_text(json.dumps(results))
            print(name, "done", flush=True)
    results.update(gallery(), trajectories=trajectories())
    RESULTS.write_text(json.dumps(results))


if __name__ == "__main__":
    command, names = (sys.argv[1:] or [""])[0], sys.argv[2:]
    if command == "compute" and set(names) <= set(EXPERIMENTS):
        compute(names or list(EXPERIMENTS))
    elif command == "gallery":
        RESULTS.write_text(json.dumps({**json.loads(RESULTS.read_text()), **gallery()}))
    elif command in ("plot", "table"):
        import tube_symmetry_plots
        getattr(tube_symmetry_plots, {"plot": "plot_all", "table": "print_results"}[command])()
    else:
        sys.exit(__doc__)
