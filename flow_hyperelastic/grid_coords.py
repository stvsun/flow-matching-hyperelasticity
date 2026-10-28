"""
Grid-aware maps from a physical coordinate (a stretch or an invariant) to a
pixel of a tensor-product grid.

Every bilinear lookup of the pipeline (``torch.nn.functional.grid_sample``)
and every pixel margin used to map a physical coordinate ``x`` on an axis
``a_0 < ... < a_{N-1}`` with the affine map

    2 (x - a_0) / (a_{N-1} - a_0) - 1                      (align_corners=True)

which is correct only when the axis is uniformly spaced. On a graded grid
(for example linear lambda_1 x log lambda_3) it reads the wrong pixel without
any error: the exact Ogden-1972 floor of the bilinear path-stress evaluator
rises from about 1 % to 6.3 / 30.3 / 122.7 % (uni / ps / eq) and the training
loading paths sit 21-25 pixels off the paths
(experiments/20260925_fixes_and_retraining/basis_study/README.md).

This module maps through the fractional pixel index of the actual axis,

    idx(x) = k + (x - a_k) / (a_{k+1} - a_k),     a_k <= x < a_{k+1},

which equals ``np.interp(x, axis, arange(N))`` inside the axis range. Outside
the range the two end cells are extended linearly (end spacing), which is
exactly what the affine map does on a uniform axis, so the out-of-range and
border behaviour of every caller (grid_sample 'border' padding, clamps) is
unchanged on a uniform axis.

``grid_map`` (accepted by every caller that builds grid_sample coordinates):

  'auto'   (default) the legacy affine map from the end points when the axis is
           uniform (every node within ``UNIFORM_TOL_PX`` pixel of
           ``linspace(a_0, a_{N-1}, N)``; the two maps then differ by at most
           that much), so results on the shipped linear grid are bitwise
           unchanged; the fractional index otherwise.
  'index'  the fractional index on every axis (on a uniform float64 axis it
           differs from the affine map by round-off, ~1e-15).
  'linear' legacy: the affine map from the end points on ANY axis. Wrong on a
           graded axis; reproduces the pre-2026-09-25 results there.

The numpy functions work in float64. The torch functions work in the dtype
and on the device of the query tensor (CPU or CUDA), use ``torch.searchsorted``
plus a linear interpolation, and are differentiable with respect to the query
values (d idx / dx = 1 / (a_{k+1} - a_k)) and, when the axis is passed as a
tensor that requires grad and ``grid_map='index'``, with respect to the axis
nodes.
"""
from __future__ import annotations

import numpy as np

GRID_MAPS = ("auto", "index", "linear")
# A node may deviate this many pixels from linspace(a_0, a_{N-1}, N) and the
# axis still counts as uniform ('auto' then uses the legacy affine map). 1e-4
# px admits axes stored in float32 (~4e-6 px on the shipped grid) and rejects
# any real grading (the log-lambda_3 axis of a graded grid deviates by ~20 px).
UNIFORM_TOL_PX = 1e-4


# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------
def as_axis(grid, dim=0):
    """1-D float64 axis from a 1-D axis or a 2-D ``meshgrid(..., indexing='ij')``
    array: ``grid[:, 0]`` for ``dim=0`` (rows, axis 2 of the image, lambda_1 /
    I_1), ``grid[0, :]`` for ``dim=1`` (columns, axis 3, lambda_3 / I_2)."""
    try:
        import torch
        if isinstance(grid, torch.Tensor):
            grid = grid.detach().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim == 1:
        return g
    if g.ndim == 2:
        if dim == 0:
            return np.ascontiguousarray(g[:, 0])
        if dim == 1:
            return np.ascontiguousarray(g[0, :])
        raise ValueError(f"dim must be 0 or 1, got {dim!r}")
    raise ValueError(f"grid axis must be 1-D (or a 2-D meshgrid), got shape {g.shape}")


def check_axis(axis):
    """The axis as a 1-D float64 array; ValueError unless it has >= 2 finite,
    strictly increasing nodes."""
    ax = np.asarray(axis, dtype=np.float64)
    if ax.ndim != 1 or ax.size < 2:
        raise ValueError(f"grid axis must be 1-D with at least 2 nodes, got shape {ax.shape}")
    if not np.all(np.isfinite(ax)):
        raise ValueError("grid axis has non-finite nodes")
    if np.any(np.diff(ax) <= 0):
        raise ValueError("grid axis must be strictly increasing for the fractional-index map")
    return ax


def uniform_deviation_px(axis):
    """max_i |a_i - (a_0 + i h)| / |h| with h = (a_{N-1} - a_0)/(N-1): how many
    pixels the affine map can be off anywhere on the axis (inf if h == 0)."""
    ax = np.asarray(axis, dtype=np.float64).ravel()
    n = ax.size
    if n < 2 or not np.all(np.isfinite(ax)):
        return float("inf")
    h = (ax[-1] - ax[0]) / (n - 1)
    if h == 0:
        return float("inf")
    lin = ax[0] + h * np.arange(n)
    return float(np.max(np.abs(ax - lin)) / abs(h))


def is_uniform(axis, tol_px=UNIFORM_TOL_PX):
    """True when every node lies within ``tol_px`` pixel of the uniform axis
    with the same end points."""
    return uniform_deviation_px(axis) <= tol_px


def resolve_grid_map(axis, grid_map="auto", tol_px=UNIFORM_TOL_PX):
    """'linear' or 'index': the map ``grid_map`` uses on this axis."""
    if grid_map not in GRID_MAPS:
        raise ValueError(f"grid_map must be one of {GRID_MAPS}, got {grid_map!r}")
    if grid_map == "auto":
        return "linear" if is_uniform(axis, tol_px) else "index"
    return grid_map


# ---------------------------------------------------------------------------
# numpy (float64)
# ---------------------------------------------------------------------------
def fractional_index(axis, values):
    """Fractional pixel index of ``values`` on ``axis`` (float64, same shape).

    Piecewise-linear in x: ``np.interp(values, axis, arange(N))`` inside
    [a_0, a_{N-1}] (to round-off), linear extrapolation with the end spacing
    outside. Nodes map to their integer index exactly. NaN stays NaN.
    """
    ax = check_axis(axis)
    v = np.asarray(values, dtype=np.float64)
    n = ax.size
    k = np.clip(np.searchsorted(ax, v, side="right") - 1, 0, n - 2)
    x0 = ax[k]
    return k + (v - x0) / (ax[k + 1] - x0)


def index_to_value(axis, index):
    """Inverse of :func:`fractional_index`: the physical coordinate at a
    fractional pixel index (linear extrapolation with the end spacing)."""
    ax = check_axis(axis)
    idx = np.asarray(index, dtype=np.float64)
    n = ax.size
    kf = np.floor(idx)
    k = np.clip(np.where(np.isfinite(kf), kf, 0.0), 0, n - 2).astype(np.int64)
    x0 = ax[k]
    return x0 + (idx - k) * (ax[k + 1] - x0)


def index_to_normalised(index, n, align_corners=True):
    """grid_sample coordinate in [-1, 1] of a fractional pixel index on an
    axis of ``n`` nodes (numpy or torch)."""
    if align_corners:
        return 2.0 * index / (n - 1) - 1.0
    return (2.0 * index + 1.0) / n - 1.0


def normalised_to_index(coord, n, align_corners=True):
    """Inverse of :func:`index_to_normalised` (numpy or torch)."""
    if align_corners:
        return (coord + 1.0) * (n - 1) / 2.0
    return ((coord + 1.0) * n - 1.0) / 2.0


def linear_normalised(values, lo, hi, n=None, align_corners=True):
    """The legacy affine map 2 (x - lo)/(hi - lo) - 1 (align_corners=True),
    written exactly as the pre-2026-09-25 callers wrote it (numpy or torch)."""
    if align_corners:
        return 2.0 * (values - lo) / (hi - lo) - 1.0
    if n is None:
        raise ValueError("align_corners=False needs the node count n")
    return index_to_normalised((values - lo) / (hi - lo) * (n - 1), n, align_corners=False)


def to_normalised(axis, values, align_corners=True, grid_map="auto"):
    """grid_sample coordinate (float64 numpy) of physical ``values`` on
    ``axis`` (see the module docstring for ``grid_map``)."""
    ax = np.asarray(axis, dtype=np.float64).ravel()
    method = resolve_grid_map(ax, grid_map)
    v = np.asarray(values, dtype=np.float64)
    if method == "linear":
        return linear_normalised(v, float(ax[0]), float(ax[-1]), ax.size, align_corners)
    return index_to_normalised(fractional_index(ax, v), ax.size, align_corners)


def from_normalised(axis, coord, align_corners=True, grid_map="auto"):
    """Physical coordinate (float64 numpy) of a grid_sample coordinate: the
    inverse of :func:`to_normalised` for the same ``grid_map``."""
    ax = np.asarray(axis, dtype=np.float64).ravel()
    method = resolve_grid_map(ax, grid_map)
    c = np.asarray(coord, dtype=np.float64)
    idx = normalised_to_index(c, ax.size, align_corners)
    if method == "linear":
        return ax[0] + idx / (ax.size - 1) * (ax[-1] - ax[0])
    return index_to_value(ax, idx)


def offset_by_fraction(axis, value, frac, grid_map="auto"):
    """``value`` moved by ``frac`` of the axis: 'linear' moves it by
    frac * (a_{N-1} - a_0) in physical units (the legacy margins), 'index' by
    frac * (N - 1) pixels. The two agree on a uniform axis."""
    ax = np.asarray(axis, dtype=np.float64).ravel()
    method = resolve_grid_map(ax, grid_map)
    if method == "linear":
        lo, hi = float(ax.min()), float(ax.max())
        return value + frac * (hi - lo)
    return float(index_to_value(ax, fractional_index(ax, value) + frac * (ax.size - 1)))


# ---------------------------------------------------------------------------
# torch (dtype / device of the query)
# ---------------------------------------------------------------------------
def _axis_tensor(axis, like):
    import torch
    if isinstance(axis, torch.Tensor):
        ax = axis.to(dtype=like.dtype, device=like.device)
    else:
        ax = torch.as_tensor(check_axis(axis), dtype=like.dtype, device=like.device)
    if ax.dim() != 1 or ax.shape[0] < 2:
        raise ValueError(f"grid axis must be 1-D with at least 2 nodes, got shape {tuple(ax.shape)}")
    return ax


def fractional_index_torch(axis, values):
    """Torch version of :func:`fractional_index` (dtype/device of ``values``).

    ``axis``: numpy array (checked, strictly increasing) or a 1-D tensor
    (used as given, so gradients reach it). Differentiable with respect to
    ``values`` and a tensor ``axis``.
    """
    import torch
    ax = _axis_tensor(axis, values)
    n = ax.shape[0]
    v = values.reshape(-1).contiguous()
    k = torch.searchsorted(ax.detach().contiguous(), v.detach(), right=True) - 1
    k = k.clamp(0, n - 2)
    x0 = ax[k]
    idx = k.to(values.dtype) + (v - x0) / (ax[k + 1] - x0)
    return idx.reshape(values.shape)


def to_normalised_torch(axis, values, align_corners=True, grid_map="auto"):
    """Torch version of :func:`to_normalised`. With 'linear' (or 'auto' on a
    uniform axis) it evaluates the legacy expression with the axis end points
    as Python floats, bitwise as the pre-2026-09-25 callers did."""
    import torch
    if isinstance(axis, torch.Tensor):
        ax_np = axis.detach().cpu().numpy().astype(np.float64).ravel()
    else:
        ax_np = np.asarray(axis, dtype=np.float64).ravel()
    method = resolve_grid_map(ax_np, grid_map)
    if method == "linear":
        return linear_normalised(values, float(ax_np[0]), float(ax_np[-1]), ax_np.size, align_corners)
    idx = fractional_index_torch(axis if isinstance(axis, torch.Tensor) else ax_np, values)
    return index_to_normalised(idx, ax_np.size, align_corners)
