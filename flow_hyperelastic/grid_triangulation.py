"""Deterministic triangulation of the constitutive grid.

Both mesh evaluators (mesh_stress_operator.MeshStressOperator and
mesh_output.ConstitutiveMeshModel) triangulate the admissible grid nodes with
scipy's Delaunay (qhull). On a tensor grid, in stretches or in log stretches,
every cell is a rectangle whose four corners lie on one circle, so the
Delaunay criterion does not decide the cell diagonal: qhull picks one per
cell from round-off, and the choice changes with the platform, the scipy
version and 1e-12 perturbations of the nodes (basis study 2026-09-25: exact
Ogden-1972 equibiaxial floor 3.3-4.7 % and the MPM loader's small-strain
G/mu0 0.71-1.33 over 20 interior jitters of the shipped grid).

Rules (``triangulate(points, rule)``):

'grid_bs' (default)
    The Delaunay triangulation in which every tie is decided as in the
    Delaunay triangulation of the affinely sheared points
    ``p' = p @ A.T``, ``A = [[1, s], [0, 1]]`` (x' = x + s y), with
    ``s = SHEAR * (x range) / (y range)``. A shear turns each grid rectangle
    into a parallelogram whose shorter diagonal runs from the cell's top-left
    to its bottom-right corner (axis 0 horizontal, axis 1 vertical): the
    "backslash" diagonal, in every full cell. Implementation: qhull
    triangulates the ORIGINAL points exactly as before; each interior edge
    whose two triangles are cocircular to within ``TIE_TOL`` (relative
    incircle determinant, original coordinates) is then flipped or kept
    according to the in-circle test of the sheared coordinates (Lawson
    flips restricted to ties, repeated until none applies). Every decision
    with a margin above TIE_TOL is qhull's, i.e. the true Delaunay one, and
    the convex hull is qhull's, so exactly collinear boundary rows and
    columns stay free of zero-area triangles. Hull nodes that are collinear
    only to round-off are another matter: a staircase of grid nodes along a
    straight admissibility boundary (lambda_2 = const on a log-log grid) or
    along a lattice line close to a curved one (the 96 / 128-point linear
    grids in stretch coordinates) can get zero-area triangles from qhull
    (option Qt), whose face gradients are unbounded (1e13-1e15 on an O(1)
    surface) and spread to the vertex gradients of their three nodes; and
    whether such a node lies on the hull or 1e-16 inside it changes under
    1e-12 jitter. 'grid_bs' removes every triangle of area <=
    DEGENERATE_AREA_FRACTION x median that has an edge on the boundary,
    repeatedly (a removal can expose the next one of a fan), and takes the
    boundary edges of the remaining triangles as ``convex_hull``; a query
    qhull locates in a removed triangle (it lies on the hull within qhull's
    tolerance) is assigned to the neighbouring triangle that contains it
    best, so the in/out classification stays qhull's. PRUNE_DEGENERATE_HULL
    = False keeps them (the grid_bs triangulation before 2026-09-25's review
    fix; identical wherever there are none, e.g. the shipped and G1 grids).
    A triangulation that still has degenerate triangles or unresolved ties
    afterwards warns (RuntimeWarning); so does 'delaunay' when qhull made
    degenerate triangles. (Running qhull on the sheared
    coordinates themselves, the first design, is not robust: the rounded
    sum x + s y makes the exactly collinear boundary columns collinear only
    to round-off, and qhull then triangulates them with fans of zero-area
    triangles, e.g. 62 on the shipped 64x64 grid in stretch coordinates at
    s = 1e-3.) Simplices are returned in a canonical order (counter-clockwise,
    smallest vertex index first, rows sorted), so the triangulation of a
    given point set does not depend on qhull's internal ordering;
    ``transform`` is computed from the original coordinates;
    ``find_simplex`` locates with qhull's triangulation and maps to the
    flipped triangles by exact geometry.
'delaunay' (legacy)
    Plain ``scipy.spatial.Delaunay(points)``: simplices, transform,
    find_simplex and convex_hull are qhull's own arrays and methods, so every
    caller reproduces its previous result bit for bit.

Barycentric coordinates and convex hulls are invariant under affine maps, so
the hull, the in/out classification of queries and the barycentric
interpolation are those of the original geometry; only the cell diagonals
(and any other exact tie) differ between the rules.

The process-wide default used when a caller passes ``triangulation=None`` is
'grid_bs'. It can be changed with ``set_default_rule`` / ``using_rule`` (a
context manager) or the environment variable FLOW_MESH_TRIANGULATION
('grid_bs' | 'delaunay'), so code paths that build an evaluator without
exposing the option (training-loss operators, correctors, selection and
comparison scripts) can reproduce the legacy numbers; a warning is issued
once when the environment selects a non-default rule. An explicit
``triangulation=`` argument and set_default_rule take precedence over the
environment.

Diagnostics on every triangulation: ``sliver_ratio`` = smallest / median
triangle area (original coordinates), ``n_degenerate`` (area <= 1e-12 of the
median, among the returned triangles), ``n_pruned`` (degenerate boundary
triangles grid_bs removed), ``n_ties``, ``n_flipped``, ``n_ties_unresolved``
(interior edges of the returned triangulation that are ties the shear does
not decide either, left as qhull made them) and ``info()``.

``triangulate_cached(points, rule)`` returns the same triangulation from a
small process-local LRU (``CACHE_SIZE`` entries) keyed on the resolved rule,
the module constants above and the sha256 of the points as contiguous
float64 (plus their shape); the mesh evaluators, which re-triangulate the
same grid nodes for every member and mode, use it. The cached object is
shared and must not be mutated (its points, simplices, convex_hull, coplanar
and transform are read-only); ``clear_triangulation_cache()`` empties it.
``triangulate`` is never cached.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import warnings

import numpy as np
from scipy.spatial import Delaunay

RULES = ("grid_bs", "delaunay")
DEFAULT_RULE = "grid_bs"
ENV_VAR = "FLOW_MESH_TRIANGULATION"
# Tie-break shear, relative to the coordinate ranges (x' = x + SHEAR * (dx/dy) y).
SHEAR = 1.0e-4
# Relative in-circle determinant (translated to the fourth point, scaled by the
# largest distance to it) below which an edge counts as a tie. Round-off gives
# ~1e-16, 1e-12 node jitter ~1e-10; the sheared test of a grid cell ~1e-5..1e-4.
TIE_TOL = 1.0e-8
# A flip needs both new triangles to have at least this fraction of the area
# of the pair (strictly convex quadrilateral).
FLIP_MIN_AREA_FRACTION = 1.0e-6
DEGENERATE_AREA_FRACTION = 1.0e-12
# grid_bs removes degenerate triangles on the boundary (module docstring);
# False = the grid_bs triangulation before that fix (qhull's zero-area hull
# triangles kept).
PRUNE_DEGENERATE_HULL = True
_MAX_FLIP_PASSES = 50

_default_override = None
_env_warned = set()


def _check_rule(rule):
    if rule not in RULES:
        raise ValueError("triangulation must be one of %s, got %r" % (RULES, rule))
    return rule


def set_default_rule(rule):
    """Set the process-wide rule used for ``triangulation=None`` (None
    restores the default, 'grid_bs' or $FLOW_MESH_TRIANGULATION)."""
    global _default_override
    _default_override = None if rule is None else _check_rule(rule)


@contextlib.contextmanager
def using_rule(rule):
    """Context manager: ``set_default_rule(rule)`` for the block, then the
    previous setting (None leaves the default untouched)."""
    global _default_override
    previous = _default_override
    if rule is not None:
        set_default_rule(rule)
    try:
        yield resolve_rule(None)
    finally:
        _default_override = previous


def default_rule():
    """The rule used when a caller passes ``triangulation=None``."""
    if _default_override is not None:
        return _default_override
    env = os.environ.get(ENV_VAR)
    if env:
        rule = _check_rule(env.strip())
        if rule != DEFAULT_RULE and rule not in _env_warned:
            _env_warned.add(rule)
            warnings.warn("%s=%s: constitutive meshes use the %r triangulation instead of the "
                          "default %r" % (ENV_VAR, rule, rule, DEFAULT_RULE), RuntimeWarning, stacklevel=3)
        return rule
    return DEFAULT_RULE


def resolve_rule(rule=None):
    """``rule`` validated, or the default rule when it is None."""
    return default_rule() if rule is None else _check_rule(rule)


def triangulate(points, rule=None):
    """Triangulation of the (N, 2) points with the given rule (see the
    module docstring); ``rule=None`` = ``default_rule()``."""
    return GridTriangulation(points, rule)


# Process-local LRU of triangulate_cached (key -> GridTriangulation).
CACHE_SIZE = 8
_cache = collections.OrderedDict()
_cache_stats = {"hits": 0, "misses": 0}


def _cache_key(points, rule):
    a = np.ascontiguousarray(points, dtype=np.float64)
    return a, (rule, PRUNE_DEGENERATE_HULL, SHEAR, TIE_TOL, FLIP_MIN_AREA_FRACTION,
               DEGENERATE_AREA_FRACTION, _MAX_FLIP_PASSES, a.shape,
               hashlib.sha256(a.tobytes()).hexdigest())


def triangulate_cached(points, rule=None):
    """``triangulate(points, rule)`` through a process-local LRU of
    ``CACHE_SIZE`` entries: the same points (as float64), resolved rule and
    module constants return the same GridTriangulation object, identical to a
    fresh one (the construction is deterministic). The object is SHARED by
    every caller with these points and must not be mutated: it is built on a
    private copy of the points; its points, simplices, convex_hull, coplanar
    and (barycentric) transform arrays, and for rule 'delaunay' the
    forwarded neighbors and equations, are read-only; its other arrays (such
    as scipy's lazily computed vertex_to_simplex) are shared as well. Every
    call, hit or miss, issues the degenerate-triangulation RuntimeWarning an
    uncached triangulation would, from one statement (attributed to the
    caller of triangulate_cached). ``clear_triangulation_cache()`` empties
    the cache, ``triangulation_cache_info()`` reports its use."""
    rule = resolve_rule(rule)
    a, key = _cache_key(points, rule)
    t = _cache.get(key)
    if t is not None:
        _cache.move_to_end(key)
        _cache_stats["hits"] += 1
    else:
        t = GridTriangulation.__new__(GridTriangulation)
        t._build(a.copy(), rule)
        _freeze(t)
        _cache_stats["misses"] += 1
        _cache[key] = t
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    t._warn_degenerate()
    return t


def _freeze(t):
    """Make the shared arrays of a cached triangulation read-only (for rule
    'delaunay' scipy's barycentric transform is computed first; its values
    do not depend on when)."""
    arrays = [t.points, t.simplices, t.convex_hull, t.coplanar, t.transform]
    if t.rule == "delaunay":
        arrays += [t._tri.neighbors, t._tri.equations]
    else:
        arrays += [t._groups, t._rank, t._removed_row, t._removed_groups]
    for arr in arrays:
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False


def clear_triangulation_cache():
    """Empty the triangulate_cached LRU (and reset its counters)."""
    _cache.clear()
    _cache_stats["hits"] = 0
    _cache_stats["misses"] = 0


def triangulation_cache_info():
    """{'hits', 'misses', 'size', 'maxsize'} of the triangulate_cached LRU."""
    return {"hits": _cache_stats["hits"], "misses": _cache_stats["misses"],
            "size": len(_cache), "maxsize": CACHE_SIZE}


# ---------------------------------------------------------------------------
# geometry helpers (vectorised)
# ---------------------------------------------------------------------------

def _orient(a, b, c):
    """Twice the signed area of the triangles (a, b, c) (rows)."""
    return ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
            - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _incircle_rel(a, b, c, d, shear=0.0):
    """Relative in-circle determinant: > 0 when d lies inside the circle
    through (a, b, c), < 0 outside, ~0 for four cocircular points. Evaluated
    on the coordinates x + shear * y, y after translating to d and scaling by
    the largest distance from d (so the value is dimensionless, O(1) for a
    well-shaped quadrilateral)."""
    rows = []
    for p in (a, b, c):
        dx = p[:, 0] - d[:, 0]
        dy = p[:, 1] - d[:, 1]
        rows.append((dx + shear * dy, dy))
    L = np.sqrt(np.max(np.stack([x * x + y * y for x, y in rows]), axis=0))
    L = np.where(L > 0.0, L, 1.0)
    (ax, ay), (bx, by), (cx, cy) = [(x / L, y / L) for x, y in rows]
    al, bl, cl = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    det = (ax * (by * cl - bl * cy) - ay * (bx * cl - bl * cx) + al * (bx * cy - by * cx))
    o = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return det * np.sign(o)


def _neighbors(simplices):
    """(M, 3) neighbour opposite each vertex (-1 on the hull), from edge matching."""
    M = len(simplices)
    k = np.repeat(np.arange(3)[None, :], M, axis=0).ravel()
    t = np.repeat(np.arange(M), 3)
    e0 = simplices[t, (k + 1) % 3]
    e1 = simplices[t, (k + 2) % 3]
    lo, hi = np.minimum(e0, e1), np.maximum(e0, e1)
    order = np.lexsort((hi, lo))
    lo, hi, t, k = lo[order], hi[order], t[order], k[order]
    nb = -np.ones((M, 3), dtype=np.int64)
    same = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])
    i = np.flatnonzero(same)
    nb[t[i], k[i]] = t[i + 1]
    nb[t[i + 1], k[i + 1]] = t[i]
    return nb


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


class GridTriangulation:
    """Triangulation with the attributes of ``scipy.spatial.Delaunay`` that
    the mesh evaluators use: ``points``, ``simplices``, ``transform``
    (barycentric transform in the ORIGINAL coordinates), ``convex_hull``,
    ``find_simplex``, ``coplanar``, ``npoints``, ``nsimplex``, ``ndim``; plus
    ``rule`` and the diagnostics listed in the module docstring. With rule
    'delaunay' every attribute is qhull's own (other Delaunay attributes are
    forwarded too)."""

    def __init__(self, points, rule=None):
        self._build(points, resolve_rule(rule))
        self._warn_degenerate()

    def _build(self, points, rule):
        """__init__ without the degenerate-triangulation warning (``rule``
        resolved); triangulate_cached issues the warning itself."""
        self.rule = rule
        pts = np.asarray(points)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points must be an (N, 2) array")
        self._tri = Delaunay(pts)
        self.points = self._tri.points
        self.ndim = 2
        self.npoints = int(self.points.shape[0])
        self.coplanar = self._tri.coplanar
        self.shear = 0.0
        self.tie_tol = TIE_TOL
        self.n_ties = 0
        self.n_flipped = 0
        self.n_ties_unresolved = 0
        self.n_pruned = 0
        if self.rule == "delaunay":
            self.simplices = self._tri.simplices
            self.convex_hull = self._tri.convex_hull
            self._groups = None
            self._rank = None
        else:
            self._build_grid_bs()
        self.nsimplex = int(self.simplices.shape[0])
        self._diagnostics()

    # -- attribute forwarding for the legacy rule -------------------------
    def __getattr__(self, name):
        # only reached for attributes not set on the instance
        if name.startswith("_") or self.__dict__.get("rule") != "delaunay":
            raise AttributeError(name)
        return getattr(self.__dict__["_tri"], name)

    @property
    def transform(self):
        if self.rule == "delaunay":
            return self._tri.transform
        return self._transform

    # -- grid_bs construction ---------------------------------------------
    def _build_grid_bs(self):
        P = self.points
        span = np.ptp(P, axis=0)
        sx = float(span[0]) if span[0] > 0 else 1.0
        sy = float(span[1]) if span[1] > 0 else 1.0
        self.shear = SHEAR * sx / sy
        S = np.array(self._tri.simplices, dtype=np.int64, copy=True)
        M = len(S)
        parent = np.arange(M)
        nb = np.array(self._tri.neighbors, dtype=np.int64, copy=True)
        n_ties = None       # ties of qhull's triangulation (first pass)
        n_unresolved = 0    # ties the sheared test does not decide (last pass)
        n_flipped = 0
        for _ in range(_MAX_FLIP_PASSES):
            t, k = np.nonzero(nb >= 0)
            u = nb[t, k]
            first = t < u
            t, k, u = t[first], k[first], u[first]
            r = S[t, k]
            p = S[t, (k + 1) % 3]
            q = S[t, (k + 2) % 3]
            w = S[u].sum(axis=1) - p - q
            tie = np.abs(_incircle_rel(P[p], P[q], P[r], P[w])) <= TIE_TOL
            if n_ties is None:
                n_ties = int(tie.sum())
            if not tie.any():
                n_unresolved = 0
                break
            t, u, r, p, q, w = (x[tie] for x in (t, u, r, p, q, w))
            sh = _incircle_rel(P[p], P[q], P[r], P[w], shear=self.shear)
            decided = np.abs(sh) > TIE_TOL
            n_unresolved = int(np.sum(~decided))
            # flip where w lies inside the sheared circle of (p, q, r) and the
            # quadrilateral p, w, q, r is strictly convex
            area_pair = np.abs(_orient(P[p], P[q], P[r])) + np.abs(_orient(P[p], P[q], P[w]))
            a1 = _orient(P[r], P[p], P[w])
            a2 = _orient(P[r], P[w], P[q])
            s_rpq = np.sign(_orient(P[r], P[p], P[q]))
            convex = ((a1 * s_rpq > FLIP_MIN_AREA_FRACTION * area_pair)
                      & (a2 * s_rpq > FLIP_MIN_AREA_FRACTION * area_pair))
            flip = decided & (sh > 0.0) & convex
            if not flip.any():
                break
            idx = np.flatnonzero(flip)
            # one flip per triangle per pass, chosen by vertex ids (not by
            # qhull's triangle order) so the result depends on geometry only
            key_lo = np.minimum(p[idx], q[idx])
            key_hi = np.maximum(p[idx], q[idx])
            idx = idx[np.lexsort((key_hi, key_lo))]
            used = np.zeros(M, dtype=bool)
            applied = 0
            for i in idx:
                ti, ui = t[i], u[i]
                if used[ti] or used[ui]:
                    continue
                used[ti] = used[ui] = True
                S[ti] = (r[i], p[i], w[i])
                S[ui] = (r[i], w[i], q[i])
                ra, rb = _find(parent, ti), _find(parent, ui)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                applied += 1
            n_flipped += applied
            nb = _neighbors(S)
        self.n_ties = int(n_ties or 0)
        self.n_flipped = int(n_flipped)
        self.n_ties_unresolved = int(n_unresolved)
        # zero-area triangles on the boundary (qhull fans on hull nodes that
        # are collinear to round-off): removed, see the module docstring
        pruned = np.zeros(M, dtype=bool)
        if PRUNE_DEGENERATE_HULL and M > 1:
            area = 0.5 * np.abs(_orient(P[S[:, 0]], P[S[:, 1]], P[S[:, 2]]))
            med = float(np.median(area))
            deg = area <= DEGENERATE_AREA_FRACTION * med if med > 0 else np.zeros(M, dtype=bool)
            while deg[~pruned].any() and (~pruned).sum() > 1:
                alive = np.flatnonzero(~pruned)
                on_boundary = (_neighbors(S[alive]) < 0).any(axis=1)
                drop = alive[on_boundary & deg[alive]]
                if drop.size == 0 or drop.size == alive.size:
                    break
                pruned[drop] = True
        self.n_pruned = int(pruned.sum())
        kept = np.flatnonzero(~pruned)
        if self.n_pruned:
            # ties of the returned triangulation that the shear leaves open
            # (the removed triangles' edges were such ties: the in-circle test
            # of a zero-area triangle decides nothing)
            self.n_ties_unresolved = self._count_unresolved(P, S[kept], self.shear)
        # canonical form: counter-clockwise, smallest vertex first, rows sorted
        Sk = S[kept]
        o = _orient(P[Sk[:, 0]], P[Sk[:, 1]], P[Sk[:, 2]])
        neg = o < 0
        Sk[neg] = Sk[neg][:, [0, 2, 1]]
        shift = np.argmin(Sk, axis=1)
        cols = (np.arange(3)[None, :] + shift[:, None]) % 3
        Sk = np.take_along_axis(Sk, cols, axis=1)
        order = np.lexsort((Sk[:, 2], Sk[:, 1], Sk[:, 0]))
        self.simplices = np.ascontiguousarray(Sk[order].astype(self._tri.simplices.dtype))
        rank = -np.ones(M, dtype=np.int64)          # slot -> row of self.simplices (-1: removed)
        rank[kept[order]] = np.arange(len(kept))
        self._rank = rank
        if self.n_pruned:
            # the boundary of the remaining triangles (it runs through the
            # round-off-collinear nodes instead of along qhull's chord)
            nbk = _neighbors(self.simplices)
            t, k = np.nonzero(nbk < 0)
            hull = np.sort(np.column_stack([self.simplices[t, (k + 1) % 3],
                                            self.simplices[t, (k + 2) % 3]]), axis=1)
        else:
            hull = np.sort(np.asarray(self._tri.convex_hull), axis=1)
        self.convex_hull = np.ascontiguousarray(
            hull[np.lexsort((hull[:, 1], hull[:, 0]))].astype(self._tri.convex_hull.dtype))
        self._transform = self._barycentric_transform(self.simplices)
        # point location: qhull triangle -> the current triangles covering it
        roots = np.array([_find(parent, i) for i in range(M)])
        members = {}
        for i, root in enumerate(roots):
            members.setdefault(root, []).append(i)
        cand, removed = [], {}
        for i in range(M):
            c = [int(rank[j]) for j in members[roots[i]] if rank[j] >= 0]
            if not c:
                # a removed triangle (never flipped: it is not convex with any
                # neighbour): the remaining triangles at its nodes; find_simplex
                # keeps the one that contains the query best
                verts = np.union1d(S[i], self._tri.simplices[i])
                removed[i] = np.flatnonzero(np.isin(self.simplices, verts).any(axis=1)).tolist()
            cand.append(c)
        G = max(1, max(len(c) for c in cand))
        groups = -np.ones((M, G), dtype=np.int64)
        for i, c in enumerate(cand):
            groups[i, :len(c)] = c
        self._groups = groups
        # qhull slots of removed triangles -> row of _removed_groups (-1: none)
        self._removed_row = None
        self._removed_groups = None
        if removed:
            self._removed_row = -np.ones(M, dtype=np.int64)
            Gr = max(len(c) for c in removed.values())
            self._removed_groups = -np.ones((len(removed), Gr), dtype=np.int64)
            for row, (i, c) in enumerate(sorted(removed.items())):
                self._removed_row[i] = row
                self._removed_groups[row, :len(c)] = c

    @staticmethod
    def _count_unresolved(P, S, shear):
        """Interior edges of the triangulation S that are ties in the original
        coordinates and are not decided by the sheared in-circle test either."""
        nb = _neighbors(S)
        t, k = np.nonzero(nb >= 0)
        u = nb[t, k]
        first = t < u
        t, k, u = t[first], k[first], u[first]
        r, p, q = S[t, k], S[t, (k + 1) % 3], S[t, (k + 2) % 3]
        w = S[u].sum(axis=1) - p - q
        tie = np.abs(_incircle_rel(P[p], P[q], P[r], P[w])) <= TIE_TOL
        if not tie.any():
            return 0
        sh = _incircle_rel(P[p[tie]], P[q[tie]], P[r[tie]], P[w[tie]], shear=shear)
        return int(np.sum(np.abs(sh) <= TIE_TOL))

    def _barycentric_transform(self, S):
        P = self.points
        a, b, c = P[S[:, 0]], P[S[:, 1]], P[S[:, 2]]
        t00, t01 = a[:, 0] - c[:, 0], b[:, 0] - c[:, 0]
        t10, t11 = a[:, 1] - c[:, 1], b[:, 1] - c[:, 1]
        det = t00 * t11 - t01 * t10
        T = np.full((len(S), 3, 2), np.nan)
        ok = np.isfinite(det) & (det != 0.0)
        inv = 1.0 / det[ok]
        T[ok, 0, 0] = t11[ok] * inv
        T[ok, 0, 1] = -t01[ok] * inv
        T[ok, 1, 0] = -t10[ok] * inv
        T[ok, 1, 1] = t00[ok] * inv
        T[ok, 2, :] = c[ok]
        return T

    def _warn_degenerate(self):
        """RuntimeWarning when the returned triangulation still has zero-area
        triangles (unbounded face gradients, spread to their nodes' vertex
        gradients by both mesh evaluators) or, for grid_bs, ties the shear
        leaves to qhull's round-off."""
        problems = []
        if self.n_degenerate:
            problems.append("%d zero-area triangle(s) (area <= %.0e x median; their face gradients "
                            "are unbounded and are averaged into the vertex gradients of their nodes)"
                            % (self.n_degenerate, DEGENERATE_AREA_FRACTION))
        if self.rule == "grid_bs" and self.n_ties_unresolved:
            problems.append("%d tie(s) the grid_bs shear does not decide (left to qhull's round-off, "
                            "so not deterministic)" % self.n_ties_unresolved)
        if problems:
            hint = (" 'grid_bs' removes zero-area triangles on the boundary." if self.rule == "delaunay"
                    else "")
            warnings.warn("constitutive-mesh triangulation (%s, %d points): %s.%s"
                          % (self.rule, self.npoints, "; ".join(problems), hint),
                          RuntimeWarning, stacklevel=3)

    def _diagnostics(self):
        P = self.points
        S = self.simplices
        area = 0.5 * np.abs(_orient(P[S[:, 0]], P[S[:, 1]], P[S[:, 2]]))
        med = float(np.median(area)) if len(area) else 0.0
        self.min_area = float(area.min()) if len(area) else 0.0
        self.median_area = med
        self.sliver_ratio = self.min_area / med if med > 0 else 0.0
        self.n_degenerate = int(np.sum(area <= DEGENERATE_AREA_FRACTION * med))

    # -- queries ------------------------------------------------------------
    def find_simplex(self, xi, bruteforce=False, tol=None):
        """Index of the simplex containing each point (-1 outside), as
        scipy's Delaunay.find_simplex (same tolerance semantics: qhull's
        triangulation locates, then the point is assigned to the flipped
        triangle that contains it)."""
        if self.rule == "delaunay":
            return self._tri.find_simplex(xi, bruteforce=bruteforce, tol=tol)
        xi = np.asarray(xi, dtype=np.float64)
        shape = xi.shape[:-1]
        x = xi.reshape(-1, 2)
        s0 = np.asarray(self._tri.find_simplex(x, bruteforce=bruteforce, tol=tol)).reshape(-1)
        out = -np.ones(len(x), dtype=np.intc)
        inside = s0 >= 0
        if inside.any():
            out[inside] = self._pick(x[inside], self._groups[s0[inside]])
            if self._removed_row is not None:
                # located in a removed zero-area triangle: on the hull within
                # qhull's tolerance; the neighbouring triangle containing it best
                row = np.where(inside, self._removed_row[np.maximum(s0, 0)], -1)
                sel = row >= 0
                if sel.any():
                    out[sel] = self._pick(x[sel], self._removed_groups[row[sel]])
        return out.reshape(shape)

    def _pick(self, xq, cand):
        """For each query row the candidate triangle (rows of ``cand``, -1
        padded) whose smallest barycentric coordinate is largest."""
        if cand.shape[1] == 1:
            return cand[:, 0]
        best = np.full(len(xq), -np.inf)
        pick = cand[:, 0].copy()
        for j in range(cand.shape[1]):
            cj = cand[:, j]
            valid = cj >= 0
            T = self._transform[np.where(valid, cj, 0)]
            b01 = np.einsum("nij,nj->ni", T[:, :2, :], xq - T[:, 2, :])
            bmin = np.minimum(np.minimum(b01[:, 0], b01[:, 1]), 1.0 - b01.sum(axis=1))
            bmin = np.where(valid & np.isfinite(bmin), bmin, -np.inf)
            better = bmin > best
            best = np.where(better, bmin, best)
            pick = np.where(better, cj, pick)
        return pick

    def info(self):
        """JSON-serialisable summary (rule, tie-break parameters, diagnostics)."""
        return {"rule": self.rule, "shear": float(self.shear), "shear_relative": SHEAR,
                "tie_tol": float(self.tie_tol), "n_points": self.npoints,
                "n_simplices": self.nsimplex, "n_ties": int(self.n_ties),
                "n_flipped": int(self.n_flipped), "n_ties_unresolved": int(self.n_ties_unresolved),
                "sliver_ratio": float(self.sliver_ratio), "n_degenerate": int(self.n_degenerate),
                "n_pruned": int(self.n_pruned)}

    def __repr__(self):
        return ("GridTriangulation(rule=%r, npoints=%d, nsimplex=%d, n_flipped=%d, sliver_ratio=%.3g)"
                % (self.rule, self.npoints, self.nsimplex, self.n_flipped, self.sliver_ratio))
