import torch

from shape_funcs import check_gimp_lp

_OFFSET_CACHE = {}
_OFFSET3_CACHE = {}


def _get_offsets(device):
  key = str(device)
  offsets = _OFFSET_CACHE.get(key)
  if offsets is None:
    offsets = torch.arange(4, device=device, dtype=torch.int64)
    _OFFSET_CACHE[key] = offsets
  return offsets


def _get_offsets3(device):
  key = str(device)
  offsets = _OFFSET3_CACHE.get(key)
  if offsets is None:
    offsets = torch.arange(3, device=device, dtype=torch.int64)
    _OFFSET3_CACHE[key] = offsets
  return offsets


def gimp_get_influencing_nodes_1d(x_p, x0, h):
  """
  Return fixed 4-node stencil indices per particle in 1D.

  The stencil is [i0-1, i0, i0+1, i0+2], where i0=floor((x-x0)/h).
  """
  i0 = torch.floor((x_p - x0) / h).to(torch.int64)
  offsets = _get_offsets(x_p.device)
  return i0.unsqueeze(-1) - 1 + offsets.unsqueeze(0)


def gimp_variable_stencil_indices_2d(particle_positions, x0, y0, h, nx, ny):
  """
  Build 3x3 candidate stencil with validity mask that matches CPU gimp_preprocess_2d.

  Actual active nodes are 2x2, 2x3, 3x2, or 3x3 (4/6/9 nodes).
  """
  offsets3 = _get_offsets3(particle_positions.device)

  tx = (particle_positions[:, 0] - x0) / h
  ty = (particle_positions[:, 1] - y0) / h

  ix_min = torch.ceil(tx - 1.25).to(torch.int64).clamp(min=0, max=nx)
  ix_max = (torch.floor(tx + 1.25).to(torch.int64) + 1).clamp(min=0, max=nx)
  iy_min = torch.ceil(ty - 1.25).to(torch.int64).clamp(min=0, max=ny)
  iy_max = (torch.floor(ty + 1.25).to(torch.int64) + 1).clamp(min=0, max=ny)

  ix_1d = ix_min.unsqueeze(-1) + offsets3.unsqueeze(0)
  iy_1d = iy_min.unsqueeze(-1) + offsets3.unsqueeze(0)
  valid_x = ix_1d < ix_max.unsqueeze(-1)
  valid_y = iy_1d < iy_max.unsqueeze(-1)

  # Match numpy meshgrid flatten order: y outer, x inner.
  ix = ix_1d[:, None, :].expand(-1, 3, 3).reshape(-1, 9)
  iy = iy_1d[:, :, None].expand(-1, 3, 3).reshape(-1, 9)
  valid = (valid_y[:, :, None] & valid_x[:, None, :]).reshape(-1, 9)

  ix_clamped = ix.clamp(min=0, max=max(nx - 1, 0))
  iy_clamped = iy.clamp(min=0, max=max(ny - 1, 0))
  linear = ix_clamped * ny + iy_clamped

  return ix_clamped, iy_clamped, linear, valid


def gimp_1d_func_vectorized(xp, x_nodes, h, lp):
  check_gimp_lp(h, lp)
  r = torch.abs(xp - x_nodes)
  lp_over_h = lp / h
  half_lp_over_h = 0.5 * lp_over_h
  a = torch.clamp(h + lp / 2.0 - r, min=0.0)
  b = torch.clamp(1.0 - r / h - half_lp_over_h, min=0.0)
  c = torch.clamp(lp**2 - 4.0 * (r**2), min=0.0)
  return torch.clamp((a**2) / (2.0 * h * lp), max=half_lp_over_h) + \
    torch.clamp(b, max=lp_over_h) + c / (4.0 * h * lp)


def gimp_1d_grad_vectorized(xp, x_nodes, h, lp, legacy_sign=False):
  """dN_I/dx_p of gimp_1d_func_vectorized; the region of r = |x_p - x_I| is
  selected with strict comparisons ("gimp-gradient": "piecewise").
  legacy_sign=True: the old sign()-based selection ("legacy_sign"), which
  adds half of two regions at a branch point. See shape_funcs."""
  r = torch.abs(xp - x_nodes)
  sgn_x = torch.sign(xp - x_nodes)

  a = h + lp / 2.0 - r
  if legacy_sign:
    sgn_a = 0.5 * (1.0 + torch.sign(a))
    sgn_b = 0.5 * (1.0 + torch.sign(1.0 - r / h - lp / 2.0 / h))
    sgn_a = torch.where(sgn_b > 0.9999, torch.zeros_like(r), sgn_a)
    sgn_c = 0.5 * (1.0 + torch.sign(lp / 2.0 - r))
    sgn_b = torch.where(sgn_c > 0.9999, torch.zeros_like(r), sgn_b)
  else:
    in_c = (lp / 2.0 - r) > 0.0
    in_b = ((1.0 - r / h - lp / 2.0 / h) > 0.0) & ~in_c
    in_a = (a > 0.0) & ~(in_b | in_c)
    sgn_a, sgn_b, sgn_c = (m.to(r.dtype) for m in (in_a, in_b, in_c))

  return -sgn_x * (sgn_a * a / (1.0 * h * lp) + sgn_b / h + sgn_c * r / (0.5 * h * lp))


def gimp_2d_vectorized_fixed_stencil(particle_positions, x0, y0, h, nx, ny, legacy_sign=False):
  """Compute GIMP weights/gradients on CPU-matching variable support (up to 3x3).
  legacy_sign: "gimp-gradient" == "legacy_sign" (see gimp_1d_grad_vectorized)."""
  lp = h / 2.0

  ix, iy, linear, valid = gimp_variable_stencil_indices_2d(
    particle_positions, x0, y0, h, nx, ny
  )

  x_coords = x0 + ix.to(dtype=particle_positions.dtype) * h
  y_coords = y0 + iy.to(dtype=particle_positions.dtype) * h

  x_p = particle_positions[:, 0].unsqueeze(1)
  y_p = particle_positions[:, 1].unsqueeze(1)

  n_x = gimp_1d_func_vectorized(x_p, x_coords, h, lp)
  n_y = gimp_1d_func_vectorized(y_p, y_coords, h, lp)
  dn_x = gimp_1d_grad_vectorized(x_p, x_coords, h, lp, legacy_sign)
  dn_y = gimp_1d_grad_vectorized(y_p, y_coords, h, lp, legacy_sign)

  w = n_x * n_y
  dw_dx = dn_x * n_y
  dw_dy = n_x * dn_y

  mask = valid.to(dtype=particle_positions.dtype)
  w = w * mask
  dw_dx = dw_dx * mask
  dw_dy = dw_dy * mask

  dw = torch.stack([dw_dx, dw_dy], dim=-1)

  return ix, iy, linear, valid, w, dw
