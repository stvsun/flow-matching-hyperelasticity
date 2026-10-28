import math

import numpy as np


"""
  Solver options shared by the MPM solvers (2-D and 3-D, NumPy and torch).
  The first value of each tuple is the default.

  "velocity-gradient": L_ij = sum_I v_Ii dN_I/dx_j enters the update
    F_{n+1} = (I + dt L) F_n. "L" (default) is that update;
    "legacy_transposed" uses L^T (bitwise the solvers before 2026-10),
    which reverses the spin W = (L - L^T)/2.
  "grid-node-spacing": "exact" (default) places the nodes of an axis at
    start + h*k, so the node spacing is the h the GIMP weights use; when the
    body length is a multiple of h this is the legacy node array bit for bit
    (the 2-D x axis, symmetric about x = 0, is extended at both ends).
    "legacy_linspace" spreads 7 + round(len/h) nodes over
    [start, start + len + 6h], i.e. a spacing != h (and sum_I N_I != 1)
    whenever len/h is not an integer. On an aligned axis np.linspace can
    leave the node of a boundary plane at +O(1e-15 h) instead of 0 (e.g.
    +8.7e-19 m for len = 40 mm, h = 1 mm); under "exact" a node within
    1e-9 h of the plane counts as on it (plane_mask), under
    "legacy_linspace" only nodes <= 0 do (bitwise the solvers before 2026-10).
  "heat-flux-law" (2-D thermo-mechanical solvers): "fourier" (default) keeps
    the particle heat flux q = -k grad T, so C_I dT_I/dt = sum_p V_p
    grad N_I . q_p conducts heat from hot to cold; "legacy_reversed" keeps
    q = +k grad T (bitwise the solvers before 2026-10: anti-diffusion).
  "gimp-gradient": dN_I/dx of the GIMP kernel, which is piecewise in
    r = |x_p - x_I| (inner r < lp/2, middle lp/2 <= r < h - lp/2, outer
    h - lp/2 <= r < h + lp/2) and C1 (for lp = h/2). "piecewise" (default)
    takes the derivative of the one region that contains r (strict
    comparisons; at a branch point both neighbouring regions give the same
    value, -sign(x_p - x_I)/h). "legacy_sign" (bitwise the solvers before
    2026-10) selects the regions with sign(), which is 0 at a branch point,
    so there half of each neighbouring region is added: dN/dx = -1.5/h
    instead of -1/h and sum_I x_I dN_I/dx = 1.5 instead of 1. Particles start
    at h/4 + k h/2 from the nodes, i.e. on the branch points, so wherever
    round-off leaves the sign() argument exactly 0 (always for binary-
    fraction coordinates, mostly for h = 1e-3) L and the internal force of a
    particle are 1.5x too large in each direction it has not yet moved off
    them; where round-off zeroes it for only one of the two nearest nodes
    (some particles of the 2-D solvers' centred x axis) sum_I dN_I/dx = 0
    fails as well. The two forms differ only where an old sign() argument
    is exactly 0.
"""
VELOCITY_GRADIENT_MODES = ("L", "legacy_transposed")
GRID_NODE_SPACING_MODES = ("exact", "legacy_linspace")
HEAT_FLUX_LAWS = ("fourier", "legacy_reversed")
GIMP_GRADIENT_MODES = ("piecewise", "legacy_sign")
_ALIGN_TOL = 1e-9
_PLANE_TOL = 1e-9


def config_choice(config, key, choices):
  """config[key] (choices[0] when absent); ValueError for any other value."""
  val = config.get(key, choices[0])
  if val not in choices:
    raise ValueError(f"config '{key}' must be one of {choices}, got {val!r}")
  return val


def grid_axis_layout(length, h, mode="exact"):
  """(n_nodes, legacy) of a background-grid axis covering a body of extent
  ``length`` with 3 cells of padding on each side. legacy=True: the axis is
  np.linspace(start, start + length + 6h, n_nodes), the old construction
  (used by "legacy_linspace", and by "exact" when length is a multiple of h,
  where it already has spacing h); legacy=False: the nodes are
  start + h*k, k = 0..n_nodes-1, n_nodes = 7 + ceil(length/h)."""
  if mode not in GRID_NODE_SPACING_MODES:
    raise ValueError(f"grid-node-spacing must be one of {GRID_NODE_SPACING_MODES}, got {mode!r}")
  ratio = length / h
  if mode == "legacy_linspace" or abs(ratio - round(ratio)) < _ALIGN_TOL:
    return 7 + round(ratio), True
  return 7 + int(math.ceil(ratio - _ALIGN_TOL)), False


def grid_axis_nodes(start, stop, length, h, mode="exact", centred=False):
  """Node coordinates of one grid axis (see grid_axis_layout). ``start`` and
  ``stop`` are the legacy end points (stop = start + length + 6h), passed as
  the solver computes them so the legacy array is reproduced bit for bit.
  centred=True (a body symmetric about (start + stop)/2, e.g. the 2-D x axis
  about x = 0): the extra length of a non-aligned "exact" axis is split
  evenly between its two ends, so the nodes stay mirror-symmetric."""
  n_nodes, legacy = grid_axis_layout(length, h, mode)
  if legacy:
    return np.linspace(start, stop, n_nodes, endpoint=True)
  if centred:
    return 0.5 * (start + stop) + h * (np.arange(n_nodes) - 0.5 * (n_nodes - 1))
  return start + h * np.arange(n_nodes)


def plane_mask(nodes, h, mode="exact"):
  """Mask of the nodes of an axis (NumPy array or torch tensor) on or below
  the boundary plane at 0 (the rigid wall y = 0 and the symmetry planes
  x = 0, z = 0 of the 3-D solvers), the nodes their clamps act on. "exact":
  nodes <= 1e-9 h, so the plane node is clamped when np.linspace leaves it at
  +O(1e-15 h) (aligned axes, see "grid-node-spacing"); every other node lies
  about h or more from the plane, so the mask is the old one wherever that
  was right. "legacy_linspace": nodes <= 0.0, bitwise the solvers before
  2026-10 (which then clamp the node one cell below the plane)."""
  if mode not in GRID_NODE_SPACING_MODES:
    raise ValueError(f"grid-node-spacing must be one of {GRID_NODE_SPACING_MODES}, got {mode!r}")
  return nodes <= (_PLANE_TOL * float(h) if mode == "exact" else 0.0)


def check_gimp_lp(h, lp):
  """The GIMP kernels below are the cpGIMP kernel only for lp = h/2 (their
  middle term saturates at lp/h, which equals the correct 1 - lp/h only
  there). Every solver uses lp = h/2; refuse anything else."""
  if abs(lp - 0.5 * h) > 1e-12 * abs(h):
    raise ValueError(f"GIMP kernel implemented for lp = h/2 only, got lp = {lp!r}, h = {h!r}")


def gimp_get_influencing_nodes_1d(x_p, lp, x_nodes, h):
  """
    Get all node indices in 1D whose shape functions overlap with a particle.

    Parameters:
    x_p : float
        Particle center.
    lp : float
        Particle length.
    x_nodes : np.ndarray
        1D array of node positions.
    h : float
        Grid spacing.

    Returns:
    indices : list
        List of grid node indices influencing this particle.
  """
  x_min = x_p - lp / 2
  x_max = x_p + lp / 2

  i_min = np.searchsorted(x_nodes, x_min - h, side='left')
  i_max = np.searchsorted(x_nodes, x_max + h, side='right')

  return list(range(i_min, i_max))


def gimp_preprocess_2d(
    particle_positions,
    x_nodes_x, x_nodes_y,
    h
):
  """
    Preprocess GIMP node-particle associations for all particles.

    Parameters:
    particle_positions : ndarray of shape (N, 2)
        Particle center positions.
    particle_sizes : ndarray of shape (N, 2)
        Particle sizes.
    x_nodes_x, x_nodes_y : 1D arrays
        Grid node coordinates in x and y.
    hx, hy : float
        Grid spacing.

    Returns:
    particle_node_map : list of list of tuples
        For each particle, list of (ix, iy) node indices influencing it.
  """
  lp = h / 2.
  particle_node_map = []

  for p in range(particle_positions.shape[0]):
    x_p, y_p = particle_positions[p]

    #idx_x = gimp_get_influencing_nodes_1d(x_p, lp, x_nodes_x, h)
    #idx_y = gimp_get_influencing_nodes_1d(y_p, lp, x_nodes_y, h)
    #node_pairs = [(i, j) for i in idx_x for j in idx_y]
    
    idx_x, idx_y = np.meshgrid(
      gimp_get_influencing_nodes_1d(x_p, lp, x_nodes_x, h),
      gimp_get_influencing_nodes_1d(y_p, lp, x_nodes_y, h)
    )
    idx_x, idx_y = idx_x.flatten(), idx_y.flatten()
    particle_node_map.append((idx_x, idx_y))

  return particle_node_map


def gimp_1d_func_vectorized(xp, x_nodes, h, lp):
  check_gimp_lp(h, lp)
  r = abs(xp - x_nodes)
  a = np.maximum(0., h + lp/2. - r)
  b = np.maximum(0., 1. - r/h - lp/2./h)
  c = np.maximum(0., lp**2 - 4*(r**2))
  return np.minimum((a**2.) / (2.*h*lp), lp/2./h) +\
    np.minimum(b, lp/h) + c / (4.*h*lp)

def gimp_1d_grad_vectorized(xp, x_nodes, h, lp, legacy_sign=False):
  """dN_I/dx_p of gimp_1d_func_vectorized. The region of r = |x_p - x_I| is
  selected with strict comparisons (inner: lp/2 - r > 0; middle:
  1 - r/h - lp/(2h) > 0; outer: h + lp/2 - r > 0), so exactly one region
  contributes ("gimp-gradient": "piecewise"). legacy_sign=True: the old
  sign()-based selection ("legacy_sign", bitwise the solvers before
  2026-10), which adds half of two regions where a comparison is an
  equality (see "gimp-gradient" above)."""
  r = abs(xp - x_nodes)
  sgn_x = np.sign(xp - x_nodes)
  a = h + lp/2. - r
  if legacy_sign:
    sgn_a = .5 * (1. + np.sign(a))
    sgn_b = .5 * (1. + np.sign(1. - r/h - lp/2./h))
    sgn_a = np.where(sgn_b > .9999, np.zeros_like(r), sgn_a)
    sgn_c = .5 * (1. + np.sign(lp/2 - r))
    sgn_b = np.where(sgn_c > .9999, np.zeros_like(r), sgn_b)
  else:
    sgn_c = np.greater(lp/2 - r, 0.)
    sgn_b = np.greater(1. - r/h - lp/2./h, 0.) & ~sgn_c
    sgn_a = np.greater(a, 0.) & ~(sgn_b | sgn_c)
  return - sgn_x * (
    sgn_a * a / (1.*h*lp) + sgn_b / h + sgn_c * r / (.5*h*lp)
  )

def gimp_2d_vectorized_from_indices(
    particle_pos,
    node_indices, 
    x_nodes_x, x_nodes_y,
    h,
    legacy_sign=False
):
  """
    Compute GIMP weights and gradients for a single particle using selected grid node indices.

    Parameters:
    particle_pos : (x, y)
        Particle center.
    particle_size : (lx, ly)
        Particle size.
    node_indices : list of (ix, iy)
        Grid node indices influencing this particle.
    x_nodes_x, x_nodes_y : 1D arrays
        Full node coordinate arrays.
    hx, hy : float
        Grid spacing.
    legacy_sign : bool
        "gimp-gradient" == "legacy_sign" (see gimp_1d_grad_vectorized).

    Returns:
    result : dict
        Dictionary with keys (ix, iy), values as (weight, gradient ndarray of shape (2,))
  """
  x_p, y_p = particle_pos
  lp = h/2

  # Extract actual coordinates for the given indices
  ix_list, iy_list = node_indices
  x_coords = x_nodes_x[ix_list]
  y_coords = x_nodes_y[iy_list]
  
  # Vectorized 1D GIMP in x and y
  N_x  = gimp_1d_func_vectorized(x_p, x_coords, h, lp)
  N_y  = gimp_1d_func_vectorized(y_p, y_coords, h, lp)
  dN_x = gimp_1d_grad_vectorized(x_p, x_coords, h, lp, legacy_sign)
  dN_y = gimp_1d_grad_vectorized(y_p, y_coords, h, lp, legacy_sign)
  # Final 2D weights and gradients
  W = N_x * N_y
  dW_dx = dN_x * N_y
  dW_dy = N_x * dN_y
  W_grad = np.vstack([dW_dx, dW_dy]).T

  return W, W_grad



