"""
mpm_run_instrumentation.py
==========================
Measurement helpers shared by the rubber BVP studies (sphere-drop refinement,
Taylor bar) and their analysis scripts. Nothing here changes the numerics of a
run: the profiler only wraps methods with timers and counters.

* ``ConstitutiveProfiler``: wall time of the constitutive update (for the GPU
  solver this includes the GPU -> CPU -> GPU round trip), of the material
  evaluation (``cauchy_stress_batch``) and of the mesh query
  (``ConstitutiveMeshModel.query``); the simplex-cache hit rate
  (``cache_stats``); and, every ``bench_every`` query calls, a side benchmark
  of point location on the very points of that call, cached (the cache test
  ``_bary_in_bounds`` plus ``find_simplex`` on the misses, i.e. what ``query``
  does) against uncached (``find_simplex`` on all points). The benchmark does
  not touch the cache or the counters.
* ``interval_force``: the wall reaction from the momentum history. The
  solver's internal forces sum to zero (partition of unity of the shape-function
  gradients), so the change of the total particle momentum over an interval is
  the impulse of the boundary conditions; in y, with no gravity, that is the
  rigid-wall reaction. ``(P_k - P_{k-1}) / (t_k - t_{k-1})`` is therefore the
  exact mean wall force over each interval, not a finite-difference estimate.
* ``windowed_force``: the same over a fixed physical window (dt independent).
* ``contact_events``: contact start / end, duration, and the centre-of-mass
  rebound velocity and restitution coefficient when the contact has ended.
* ``momentum_contact_qoi``: windowed wall force, grid-contact onset impulse,
  contact events and peak after the onset of a drop (sphere study and driver).
* ``aitken``: Aitken delta-squared limit of the last three values of a
  refinement series, returned only in the geometric regime.
* ``d4_images`` / ``d4_symmetry_defect``: lateral symmetry of a particle field.
  The sphere's particle lattice is invariant under the dihedral group D4 of the
  square (4-fold rotations about the vertical axis and the mirrors x, z and the
  diagonals), in the reference configuration; the defect is the largest
  difference between a particle's value and that of its image, relative to
  max |value| (0 for an exactly D4-symmetric solution).
* ``parse_legacy_vtk``: reader for the solver's legacy ASCII VTK (all fields).
* ``git_info``: commit and dirty flag of the source tree, for run records.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def to_numpy(x):
    """numpy copy of x (numpy array or torch tensor on any device)."""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _is_cuda(solver):
    dev = getattr(solver, "device", None)
    return dev is not None and getattr(dev, "type", str(dev)) == "cuda"


def _sync(solver):
    if _is_cuda(solver):
        import torch
        torch.cuda.synchronize()


def git_info(path):
    """{'commit', 'dirty'} of the git tree containing path (None when unknown)."""
    try:
        commit = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return {"commit": commit, "dirty": bool(dirty) if commit else None}
    except Exception:
        return {"commit": None, "dirty": None}


def json_default(o):
    """json.dump fallback for numpy scalars and arrays."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=json_default)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Profiler of the constitutive update and of the mesh query
# ---------------------------------------------------------------------------
class ConstitutiveProfiler:
    """Timers and counters around a solver's constitutive update.

    attach() replaces, on the instances only, ``solver._constitutive``,
    ``solver.mat_model.cauchy_stress_batch`` and (for a mesh model)
    ``cmm.query`` / ``cmm.query_aux`` by timed wrappers that call the
    originals with the same arguments; detach() removes the wrappers. The
    returned values are the originals', so a profiled run is bitwise the
    unprofiled one.

    Diagnostic evaluations that also query the mesh (e.g. the strain energy)
    should run inside ``with profiler.excluded():`` so that they count neither
    in the timers nor in the cache statistics.
    """

    def __init__(self, solver, bench_every=50):
        self.solver = solver
        self.mat_model = getattr(solver, "mat_model", None)
        self.cmm = getattr(self.mat_model, "cmm", None)
        self.bench_every = int(bench_every)
        self._orig = {}
        self._excluded = False
        self.reset_timers()

    # -- lifecycle ------------------------------------------------------------
    def reset_timers(self):
        self.t_constitutive = 0.0
        self.n_constitutive = 0
        self.t_material = 0.0
        self.n_material = 0
        self.n_material_points = 0
        self.t_query = 0.0
        self.n_query = 0
        self.n_query_points = 0
        self.t_query_aux = 0.0
        self.n_query_aux = 0
        self.n_query_aux_points = 0
        self.bench = {"n_calls": 0, "n_points": 0, "t_cached_s": 0.0, "t_uncached_s": 0.0,
                      "n_hits": 0, "n_agree": 0}

    def reset(self):
        """Zero the timers, the hull counters and the simplex cache (cold start)."""
        self.reset_timers()
        if self.cmm is not None:
            if hasattr(self.cmm, "invalidate_cache"):
                self.cmm.invalidate_cache()
            if hasattr(self.cmm, "reset_counters"):
                self.cmm.reset_counters()

    def attach(self):
        s, mm, cmm = self.solver, self.mat_model, self.cmm
        if self._orig:
            return self
        self._orig["constitutive"] = s._constitutive
        s._constitutive = self._wrap_constitutive(s._constitutive)
        if mm is not None and hasattr(mm, "cauchy_stress_batch"):
            self._orig["material"] = mm.cauchy_stress_batch
            mm.cauchy_stress_batch = self._wrap_material(mm.cauchy_stress_batch)
        if cmm is not None and hasattr(cmm, "query"):
            self._orig["query"] = cmm.query
            cmm.query = self._wrap_query(cmm.query)
            if hasattr(cmm, "query_aux"):
                self._orig["query_aux"] = cmm.query_aux
                cmm.query_aux = self._wrap_query_aux(cmm.query_aux)
        return self

    def detach(self):
        for key, obj, name in (("constitutive", self.solver, "_constitutive"),
                               ("material", self.mat_model, "cauchy_stress_batch"),
                               ("query", self.cmm, "query"), ("query_aux", self.cmm, "query_aux")):
            if key in self._orig and name in vars(obj):
                delattr(obj, name)          # falls back to the class method
        self._orig = {}

    class _Excluded:
        def __init__(self, prof):
            self.p = prof

        def __enter__(self):
            p = self.p
            self.saved = (p.t_material, p.n_material, p.n_material_points, p.t_query, p.n_query,
                          p.n_query_points, p.t_query_aux, p.n_query_aux, p.n_query_aux_points)
            c = p.cmm
            if c is not None and hasattr(c, "_cache_hits"):
                cs = getattr(c, "_cached_simplex", None)
                self.cache = (c._cache_hits, c._cache_misses, c.n_queries, c.n_outside,
                              c.max_outside_dist, None if cs is None else cs.copy())
            else:
                self.cache = None
            p._excluded = True
            return self

        def __exit__(self, *exc):
            p = self.p
            (p.t_material, p.n_material, p.n_material_points, p.t_query, p.n_query,
             p.n_query_points, p.t_query_aux, p.n_query_aux, p.n_query_aux_points) = self.saved
            if self.cache is not None:
                c = p.cmm
                (c._cache_hits, c._cache_misses, c.n_queries, c.n_outside, c.max_outside_dist,
                 c._cached_simplex) = self.cache
            p._excluded = False
            return False

    def excluded(self):
        """Context manager: evaluations inside count in no timer or counter
        (the cache statistics and hull counters are restored on exit)."""
        return ConstitutiveProfiler._Excluded(self)

    # -- wrappers -------------------------------------------------------------
    def _wrap_constitutive(self, fn):
        def wrapped(*a, **k):
            _sync(self.solver)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            _sync(self.solver)
            if not self._excluded:
                self.t_constitutive += time.perf_counter() - t0
                self.n_constitutive += 1
            return out
        return wrapped

    def _wrap_material(self, fn):
        def wrapped(F, *a, **k):
            t0 = time.perf_counter()
            out = fn(F, *a, **k)
            self.t_material += time.perf_counter() - t0
            self.n_material += 1
            self.n_material_points += int(np.shape(F)[0]) if np.ndim(F) >= 1 else 1
            return out
        return wrapped

    def _wrap_query(self, fn):
        def wrapped(I1, I2, *a, **k):
            if not self._excluded and self.bench_every > 0:
                self._maybe_bench(I1, I2)
            t0 = time.perf_counter()
            out = fn(I1, I2, *a, **k)
            self.t_query += time.perf_counter() - t0
            self.n_query += 1
            self.n_query_points += int(np.size(I1))
            return out
        return wrapped

    def _wrap_query_aux(self, fn):
        def wrapped(I1, I2, *a, **k):
            t0 = time.perf_counter()
            out = fn(I1, I2, *a, **k)
            self.t_query_aux += time.perf_counter() - t0
            self.n_query_aux += 1
            self.n_query_aux_points += int(np.size(I1))
            return out
        return wrapped

    def _maybe_bench(self, I1, I2):
        """Every bench_every-th query call with a usable cache: time the cached
        and the uncached point location on the call's points (cache untouched)."""
        cmm = self.cmm
        cached = getattr(cmm, "_cached_simplex", None)
        n = int(np.size(I1))
        if cached is None or len(cached) != n or n == 0:
            return
        if (self.n_query % self.bench_every) != 0:
            return
        pts = np.column_stack([np.atleast_1d(np.asarray(I1, dtype=np.float64)),
                               np.atleast_1d(np.asarray(I2, dtype=np.float64))])
        t0 = time.perf_counter()
        valid = cmm._bary_in_bounds(pts, cached)
        idx = cached.copy()
        miss = ~valid
        if miss.any():
            idx[miss] = cmm.tri.find_simplex(pts[miss])
        t_c = time.perf_counter() - t0
        t0 = time.perf_counter()
        full = cmm.tri.find_simplex(pts)
        t_u = time.perf_counter() - t0
        b = self.bench
        b["n_calls"] += 1
        b["n_points"] += n
        b["t_cached_s"] += t_c
        b["t_uncached_s"] += t_u
        b["n_hits"] += int(valid.sum())
        b["n_agree"] += int(np.sum(full == idx))

    # -- report ---------------------------------------------------------------
    def summary(self, n_steps=None, n_particles=None):
        out = {
            "constitutive_s": self.t_constitutive, "constitutive_calls": self.n_constitutive,
            "material_eval_s": self.t_material, "material_eval_calls": self.n_material,
            "material_eval_points": self.n_material_points,
            "query_s": self.t_query, "query_calls": self.n_query, "query_points": self.n_query_points,
            "query_aux_s": self.t_query_aux, "query_aux_calls": self.n_query_aux,
            "query_aux_points": self.n_query_aux_points,
            # outside the material evaluation: for the GPU solver the device <-> host
            # copies of F and sigma (and det F on the device); ~0 for the CPU solver
            "roundtrip_s": max(self.t_constitutive - self.t_material, 0.0),
        }
        if self.n_constitutive:
            out["roundtrip_ms_per_step"] = 1e3 * out["roundtrip_s"] / self.n_constitutive
            out["constitutive_ms_per_step"] = 1e3 * self.t_constitutive / self.n_constitutive
        if self.n_material_points:
            out["material_eval_us_per_particle_step"] = 1e6 * self.t_material / self.n_material_points
        if self.n_query_points:
            out["query_us_per_particle_step"] = 1e6 * self.t_query / self.n_query_points
        cs = getattr(self.cmm, "cache_stats", None) if self.cmm is not None else None
        if cs is not None:
            out["cache_stats"] = dict(cs)
        b = dict(self.bench)
        if b["n_calls"]:
            b["cached_us_per_point"] = 1e6 * b["t_cached_s"] / b["n_points"]
            b["uncached_us_per_point"] = 1e6 * b["t_uncached_s"] / b["n_points"]
            b["speedup"] = b["t_uncached_s"] / max(b["t_cached_s"], 1e-30)
            b["hit_rate"] = b["n_hits"] / b["n_points"]
            b["agree_fraction"] = b["n_agree"] / b["n_points"]
        b["bench_every"] = self.bench_every
        out["locate_benchmark"] = b
        if n_steps:
            out["n_steps"] = int(n_steps)
        if n_particles:
            out["n_particles"] = int(n_particles)
        return out


# ---------------------------------------------------------------------------
# Wall force, contact and rebound from the momentum history
# ---------------------------------------------------------------------------
def interval_force(t, P):
    """Mean force over each sampling interval, (P_k - P_{k-1})/(t_k - t_{k-1}).

    t, P: (K,) sample times and total momentum (one component). Returns
    (t_mid (K-1,), F (K-1,)). With the momentum of a solver whose internal
    forces cancel, F is the exact mean boundary reaction over each interval."""
    t = np.asarray(t, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if t.shape != P.shape or t.ndim != 1:
        raise ValueError("t and P must be 1-D arrays of the same length")
    if t.size < 2:
        return np.zeros(0), np.zeros(0)
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("sample times must increase strictly")
    return 0.5 * (t[1:] + t[:-1]), np.diff(P) / dt


def windowed_force(t, P, window):
    """Mean force over consecutive windows of about ``window`` seconds (the
    samples are grouped so that each group spans the smallest whole number of
    sampling intervals >= window). Returns (t_mid, F). window <= 0 returns the
    per-interval force."""
    t = np.asarray(t, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if window is None or window <= 0 or t.size < 3:
        return interval_force(t, P)
    dt_med = float(np.median(np.diff(t)))
    k = max(1, int(np.ceil(window / dt_med - 1e-9)))
    idx = np.arange(0, t.size, k)
    if idx[-1] != t.size - 1 and t.size - 1 - idx[-1] >= max(1, k // 2):
        idx = np.append(idx, t.size - 1)
    return interval_force(t[idx], P[idx])


def contact_events(t_mid, F, frac=0.01, v_cm=None, t_v=None, v0=None):
    """Contact start/end from a wall-force history.

    Start: first time F exceeds frac * max F. End: first time after the peak
    at which F falls back below the threshold ("complete" is False when that
    never happens in the window). When the contact is complete and the
    centre-of-mass velocity history (v_cm at times t_v) is given, the rebound
    velocity is the last v_cm sample and the restitution coefficient is
    |v_rebound| / |v0|."""
    t_mid = np.asarray(t_mid, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    out = {"threshold_frac": float(frac), "peak_N": None, "t_peak_s": None, "t_start_s": None,
           "t_end_s": None, "duration_s": None, "complete": False}
    if F.size == 0 or not np.isfinite(F).any() or np.nanmax(F) <= 0:
        return out
    k_pk = int(np.nanargmax(F))
    peak = float(F[k_pk])
    thr = frac * peak
    above = F > thr
    k0 = int(np.argmax(above))
    out.update({"peak_N": peak, "t_peak_s": float(t_mid[k_pk]), "t_start_s": float(t_mid[k0])})
    after = np.where(~above[k_pk:])[0]
    if after.size:
        k1 = k_pk + int(after[0])
        out.update({"t_end_s": float(t_mid[k1]), "duration_s": float(t_mid[k1] - t_mid[k0]),
                    "complete": True})
    if out["complete"] and v_cm is not None and t_v is not None and len(v_cm):
        v_cm = np.asarray(v_cm, dtype=np.float64)
        t_v = np.asarray(t_v, dtype=np.float64)
        sel = t_v >= out["t_end_s"]
        if sel.any():
            v_reb = float(v_cm[sel][-1])
            out["v_rebound_mps"] = v_reb
            out["v_rebound_time_s"] = float(t_v[sel][-1])
            if v0:
                out["restitution"] = abs(v_reb) / abs(float(v0))
    return out


def momentum_contact_qoi(t, P_y, M, v0, window, onset, frac=0.01, gap0=None):
    """Wall force and contact of a drop on the wall y = 0 from the per-step
    total momentum P_y at times t (shared by the sphere refinement study and
    the sphere-drop driver).

    The force is windowed_force over ``window`` seconds. The lowest particles
    lie within the GIMP support of the wall nodes from t = 0, so the first
    steps remove momentum impulsively: the peak is taken for t_mid >= onset
    and that impulse, P_y(onset) - P_y(0), is returned. The contact events are
    those of the force after the onset (contact_events, with the
    centre-of-mass velocity P_y / M), except t_start_s (and duration_s): the
    numerical contact start, the first window (onset included) above
    frac x peak. With gap0 (initial height of the lowest point above the wall)
    the events also carry t_geometric_touch_s = gap0 / |v0|.

    Returns {"t_mid_s", "F_N", "post" (t_mid >= onset), "onset_impulse_Ns",
    "contact", "k_peak" (index of the peak after the onset, or None)}."""
    t = np.asarray(t, dtype=np.float64)
    P_y = np.asarray(P_y, dtype=np.float64)
    v_cm = P_y / M
    t_mid, F = windowed_force(t, P_y, window)
    post = t_mid >= onset
    k_on = int(np.searchsorted(t, onset))
    onset_impulse = float(P_y[min(k_on, P_y.size - 1)] - P_y[0])
    ev = contact_events(t_mid, np.where(post, F, 0.0), frac=frac, v_cm=v_cm, t_v=t, v0=v0)
    if ev.get("peak_N"):
        k0 = int(np.argmax(F > frac * ev["peak_N"]))
        ev["t_start_s"] = float(t_mid[k0])
        if ev.get("complete"):
            ev["duration_s"] = float(ev["t_end_s"] - ev["t_start_s"])
    if gap0 is not None:
        ev["t_geometric_touch_s"] = float(gap0 / abs(v0)) if v0 else None
    k_peak = int(np.argmax(np.where(post, F, -np.inf))) if (F.size and post.any()) else None
    return {"t_mid_s": t_mid, "F_N": F, "post": post, "onset_impulse_Ns": onset_impulse, "contact": ev,
            "k_peak": k_peak}


# ---------------------------------------------------------------------------
# Aitken extrapolation of a refinement series
# ---------------------------------------------------------------------------
def aitken(values):
    """Aitken delta-squared limit from the last three values.

    Returns {'limit', 'ratio', 'geometric'}: ratio = d2/d1 of the last two
    differences; the limit q3 - d2^2/(d2 - d1) is returned only when
    0 < ratio < 1 (monotone geometric convergence), else None."""
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    if len(v) < 3:
        return {"limit": None, "ratio": None, "geometric": False, "n": len(v)}
    q1, q2, q3 = v[-3:]
    d1, d2 = q2 - q1, q3 - q2
    ratio = d2 / d1 if d1 != 0 else None
    geo = ratio is not None and 0.0 < ratio < 1.0 and (d2 - d1) != 0
    return {"limit": (q3 - d2 * d2 / (d2 - d1)) if geo else None, "ratio": ratio,
            "geometric": bool(geo), "n": len(v)}


# ---------------------------------------------------------------------------
# Lateral (D4) symmetry of a particle field
# ---------------------------------------------------------------------------
# (x', z') -> image, for the 7 non-identity elements of the symmetry group of the square
D4_ELEMENTS = {
    "mirror_x": ((-1, 0), (0, 1)),
    "mirror_z": ((1, 0), (0, -1)),
    "mirror_diag": ((0, 1), (1, 0)),
    "mirror_antidiag": ((0, -1), (-1, 0)),
    "rot90": ((0, -1), (1, 0)),
    "rot180": ((-1, 0), (0, -1)),
    "rot270": ((0, 1), (-1, 0)),
}


def estimate_axis(pos0, search=None, quantum=1e-9):
    """(x, z) of the vertical mirror axes of a particle lattice. The mean is
    not reliable when round-off kept an asymmetric subset of the boundary
    points (it moves by tens of micrometres), nor is the bounding-box
    midpoint (a dropped pole moves it by half a spacing). Candidates are the
    midpoints of pairs of distinct coordinate values within ``search``
    (default: 10 % of the extent) of the mean; the one whose mirror maps the
    most particles onto particles wins, per axis."""
    pos0 = np.asarray(pos0, dtype=np.float64)
    keys = {tuple(k) for k in np.round(pos0 / quantum).astype(np.int64).tolist()}
    out = []
    for ax in (0, 2):
        c0 = float(pos0[:, ax].mean())
        win = float(search if search is not None else 0.1 * np.ptp(pos0[:, ax]))
        u = np.unique(np.round(pos0[:, ax] / quantum).astype(np.int64)) * quantum
        near = u[np.abs(u - c0) <= 2 * win]
        cands = {c0}
        for i in range(len(near)):
            for j in range(i, len(near)):
                m = 0.5 * (near[i] + near[j])
                if abs(m - c0) <= win:
                    cands.add(float(m))
        best, best_n = c0, -1
        for c in sorted(cands):
            img = pos0.copy()
            img[:, ax] = 2 * c - img[:, ax]
            n = sum(tuple(k) in keys for k in np.round(img / quantum).astype(np.int64).tolist())
            if n > best_n:
                best, best_n = c, n
        out.append(best)
    return tuple(out)


def d4_images(pos0, centre=None, tol=None):
    """For each D4 element, the index of every particle's image in the
    reference configuration (-1 where there is none). centre: (x, z) of the
    vertical symmetry axis (default: estimate_axis). tol: matching tolerance
    (default 1e-6 of the bounding-box size)."""
    from scipy.spatial import cKDTree
    pos0 = np.asarray(pos0, dtype=np.float64)
    if centre is None:
        centre = estimate_axis(pos0)
    cx, cz = float(centre[0]), float(centre[1])
    span = float(np.ptp(pos0, axis=0).max()) or 1.0
    tol = 1e-6 * span if tol is None else float(tol)
    tree = cKDTree(pos0)
    xr, zr = pos0[:, 0] - cx, pos0[:, 2] - cz
    out = {}
    for name, ((a, b), (c, d)) in D4_ELEMENTS.items():
        img = np.column_stack([cx + a * xr + b * zr, pos0[:, 1], cz + c * xr + d * zr])
        dist, idx = tree.query(img, k=1)
        idx = np.where(dist <= tol, idx, -1)
        out[name] = idx.astype(np.int64)
    return out, (cx, cz)


def d4_symmetry_defect(images, values=None, pos=None, pos0=None, centre=None, subset=None):
    """Largest and RMS difference between a particle's value and its image's,
    relative to max |value| over the subset. values: (N,) scalar invariant under
    D4 (e.g. sigma_yy, pressure, J). pos/pos0 (N, 3): also the displacement
    defect |Q u_p - u_{g p}| relative to max |u|. subset: boolean mask of the
    particles to compare (both the particle and its image must be in it)."""
    out = {}
    names = list(images)
    n = len(images[names[0]]) if names else 0
    sub = np.ones(n, dtype=bool) if subset is None else np.asarray(subset, dtype=bool)
    pairs = {}
    for g in names:
        idx = images[g]
        ok = (idx >= 0) & sub
        ok[ok] &= sub[idx[ok]]
        pairs[g] = (np.flatnonzero(ok), idx[ok])
    out["n_particles"] = int(sub.sum())
    out["n_unmatched"] = int(sum(int(((images[g] < 0) & sub).sum()) for g in names))
    if values is not None:
        v = np.asarray(values, dtype=np.float64)
        scale = float(np.max(np.abs(v[sub]))) if sub.any() else 0.0
        dmax, sq, cnt, worst = 0.0, 0.0, 0, None
        for g, (p, q) in pairs.items():
            if p.size == 0:
                continue
            d = np.abs(v[p] - v[q])
            if d.max() > dmax:
                dmax, worst = float(d.max()), g
            sq += float(np.sum(d * d))
            cnt += d.size
        out["value_scale"] = scale
        out["value_max_rel"] = dmax / scale if scale > 0 else 0.0
        out["value_rms_rel"] = (np.sqrt(sq / cnt) / scale) if (cnt and scale > 0) else 0.0
        out["value_worst_element"] = worst
    if pos is not None and pos0 is not None:
        pos = np.asarray(pos, dtype=np.float64)
        pos0 = np.asarray(pos0, dtype=np.float64)
        u = pos - pos0
        scale = float(np.max(np.linalg.norm(u[sub], axis=1))) if sub.any() else 0.0
        dmax, sq, cnt = 0.0, 0.0, 0
        for g, (p, q) in pairs.items():
            if p.size == 0:
                continue
            (a, b), (c, d) = D4_ELEMENTS[g]
            Qu = np.column_stack([a * u[p, 0] + b * u[p, 2], u[p, 1], c * u[p, 0] + d * u[p, 2]])
            dd = np.linalg.norm(Qu - u[q], axis=1)
            dmax = max(dmax, float(dd.max()))
            sq += float(np.sum(dd * dd))
            cnt += dd.size
        out["disp_scale_m"] = scale
        out["disp_max_rel"] = dmax / scale if scale > 0 else 0.0
        out["disp_rms_rel"] = (np.sqrt(sq / cnt) / scale) if (cnt and scale > 0) else 0.0
    return out


# ---------------------------------------------------------------------------
# Legacy ASCII VTK written by the MPM solvers
# ---------------------------------------------------------------------------
def parse_legacy_vtk(path):
    """{'points': (N, 3), <name>: (N,) or (N, 3)} for every SCALARS / VECTORS
    block of a legacy ASCII VTK written by the MPM solvers' _output_vtk."""
    with open(path) as f:
        lines = f.read().split("\n")
    out = {}
    i, n = 0, None
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("POINTS"):
            n = int(s.split()[1])
            out["points"] = np.loadtxt(lines[i + 1:i + 1 + n], dtype=np.float64).reshape(n, 3)
            i += 1 + n
            continue
        if s.startswith("VECTORS") and n is not None:
            name = s.split()[1]
            out[name] = np.loadtxt(lines[i + 1:i + 1 + n], dtype=np.float64).reshape(n, 3)
            i += 1 + n
            continue
        if s.startswith("SCALARS") and n is not None:
            name = s.split()[1]
            out[name] = np.loadtxt(lines[i + 2:i + 2 + n], dtype=np.float64).reshape(n)
            i += 2 + n
            continue
        i += 1
    return out


def vtk_symmetry_series(vtk_dir, field="sigma_yy", pattern=".vtk", lower_fraction=None):
    """D4 symmetry defect of every frame of a VTK directory (sorted by name).
    The first frame supplies the reference positions (the drivers write frame
    0 before the first step, and the particle order never changes). With
    lower_fraction, only particles whose reference height is below that
    fraction of the body's height are compared (e.g. 0.5: lower hemisphere)."""
    files = sorted(f for f in os.listdir(vtk_dir) if f.endswith(pattern))
    if not files:
        raise FileNotFoundError(f"no *{pattern} in {vtk_dir}")
    first = parse_legacy_vtk(os.path.join(vtk_dir, files[0]))
    pos0 = first["points"]
    images, centre = d4_images(pos0)
    sub = None
    if lower_fraction is not None:
        y = pos0[:, 1]
        sub = y < y.min() + float(lower_fraction) * np.ptp(y)
    rows = []
    for fn in files:
        d = first if fn == files[0] else parse_legacy_vtk(os.path.join(vtk_dir, fn))
        vals = d.get(field)
        r = d4_symmetry_defect(images, values=vals, pos=d["points"], pos0=pos0, subset=sub)
        r["file"] = fn
        rows.append(r)
    return {"vtk_dir": os.path.abspath(vtk_dir), "field": field, "centre_xz": centre,
            "lower_fraction": lower_fraction, "n_frames": len(rows), "frames": rows,
            "max_value_rel": max((r.get("value_max_rel", 0.0) for r in rows), default=None),
            "max_disp_rel": max((r.get("disp_max_rel", 0.0) for r in rows), default=None)}


def _main():
    import argparse
    ap = argparse.ArgumentParser(description="D4 lateral-symmetry defect of a sphere VTK series.")
    ap.add_argument("--vtk_dir", required=True)
    ap.add_argument("--field", default="sigma_yy")
    ap.add_argument("--lower_fraction", type=float, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = vtk_symmetry_series(a.vtk_dir, a.field, lower_fraction=a.lower_fraction)
    for r in res["frames"]:
        print(f"{r['file']}: {a.field} max rel {r.get('value_max_rel', float('nan')):.3e} "
              f"(rms {r.get('value_rms_rel', float('nan')):.3e}), displacement max rel "
              f"{r.get('disp_max_rel', float('nan')):.3e}, unmatched {r['n_unmatched']}")
    print(f"max over frames: {a.field} {res['max_value_rel']:.3e}, displacement {res['max_disp_rel']:.3e}")
    if a.json:
        write_json(a.json, res)


if __name__ == "__main__":
    _main()
