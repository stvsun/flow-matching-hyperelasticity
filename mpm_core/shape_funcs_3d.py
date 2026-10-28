import numpy as np

from shape_funcs import check_gimp_lp


def gimp_get_influencing_nodes_1d(x_p, lp, x_nodes, h):
  x_min = x_p - lp / 2.0
  x_max = x_p + lp / 2.0

  i_min = np.searchsorted(x_nodes, x_min - h, side="left")
  i_max = np.searchsorted(x_nodes, x_max + h, side="right")

  return list(range(i_min, i_max))


def gimp_preprocess_3d(
    particle_positions,
    x_nodes,
    y_nodes,
    z_nodes,
    hx,
    hy,
    hz,
):
  lp_x = hx / 2.0
  lp_y = hy / 2.0
  lp_z = hz / 2.0
  particle_node_map = []

  for p in range(particle_positions.shape[0]):
    x_p, y_p, z_p = particle_positions[p]

    idx_x = gimp_get_influencing_nodes_1d(x_p, lp_x, x_nodes, hx)
    idx_y = gimp_get_influencing_nodes_1d(y_p, lp_y, y_nodes, hy)
    idx_z = gimp_get_influencing_nodes_1d(z_p, lp_z, z_nodes, hz)
    ix, iy, iz = np.meshgrid(idx_x, idx_y, idx_z, indexing="ij")
    particle_node_map.append((ix.reshape(-1), iy.reshape(-1), iz.reshape(-1)))

  return particle_node_map


def gimp_1d_func_vectorized(xp, x_nodes, h, lp):
  check_gimp_lp(h, lp)
  r = abs(xp - x_nodes)
  a = np.maximum(0.0, h + lp / 2.0 - r)
  b = np.maximum(0.0, 1.0 - r / h - lp / 2.0 / h)
  c = np.maximum(0.0, lp**2 - 4.0 * (r**2))
  return (
    np.minimum((a**2.0) / (2.0 * h * lp), lp / 2.0 / h)
    + np.minimum(b, lp / h)
    + c / (4.0 * h * lp)
  )


def gimp_1d_grad_vectorized(xp, x_nodes, h, lp, legacy_sign=False):
  """dN_I/dx_p of gimp_1d_func_vectorized; the region of r = |x_p - x_I| is
  selected with strict comparisons ("gimp-gradient": "piecewise").
  legacy_sign=True: the old sign()-based selection ("legacy_sign"), which
  adds half of two regions at a branch point. See shape_funcs."""
  r = abs(xp - x_nodes)
  sgn_x = np.sign(xp - x_nodes)
  a = h + lp / 2.0 - r
  if legacy_sign:
    sgn_a = 0.5 * (1.0 + np.sign(a))
    sgn_b = 0.5 * (1.0 + np.sign(1.0 - r / h - lp / 2.0 / h))
    sgn_a = np.where(sgn_b > 0.9999, np.zeros_like(r), sgn_a)
    sgn_c = 0.5 * (1.0 + np.sign(lp / 2.0 - r))
    sgn_b = np.where(sgn_c > 0.9999, np.zeros_like(r), sgn_b)
  else:
    sgn_c = np.greater(lp / 2.0 - r, 0.0)
    sgn_b = np.greater(1.0 - r / h - lp / 2.0 / h, 0.0) & ~sgn_c
    sgn_a = np.greater(a, 0.0) & ~(sgn_b | sgn_c)
  return -sgn_x * (sgn_a * a / (1.0 * h * lp) + sgn_b / h + sgn_c * r / (0.5 * h * lp))


def gimp_3d_vectorized_from_indices(
    particle_pos,
    node_indices,
    x_nodes,
    y_nodes,
    z_nodes,
    hx,
    hy,
    hz,
    legacy_sign=False,
):
  """GIMP weights (n,) and gradients (n, 3) of one particle at the given node
  indices; legacy_sign: "gimp-gradient" == "legacy_sign"."""
  x_p, y_p, z_p = particle_pos
  lp_x = hx / 2.0
  lp_y = hy / 2.0
  lp_z = hz / 2.0

  ix_list, iy_list, iz_list = node_indices
  x_coords = x_nodes[ix_list]
  y_coords = y_nodes[iy_list]
  z_coords = z_nodes[iz_list]

  n_x = gimp_1d_func_vectorized(x_p, x_coords, hx, lp_x)
  n_y = gimp_1d_func_vectorized(y_p, y_coords, hy, lp_y)
  n_z = gimp_1d_func_vectorized(z_p, z_coords, hz, lp_z)

  dn_x = gimp_1d_grad_vectorized(x_p, x_coords, hx, lp_x, legacy_sign)
  dn_y = gimp_1d_grad_vectorized(y_p, y_coords, hy, lp_y, legacy_sign)
  dn_z = gimp_1d_grad_vectorized(z_p, z_coords, hz, lp_z, legacy_sign)

  w = n_x * n_y * n_z
  dw_dx = dn_x * n_y * n_z
  dw_dy = n_x * dn_y * n_z
  dw_dz = n_x * n_y * dn_z
  w_grad = np.vstack([dw_dx, dw_dy, dw_dz]).T
  return w, w_grad
