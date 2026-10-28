"""
render_sphere_surface_pyvista.py
================================
Reconstruct the deformed sphere surface per-frame from the outer layer of
MPM particles, interpolate σ_yy from the full particle cloud onto that
surface, and render with a three-light PyVista scene (proper specular /
diffuse shading). Produces a grid of N frames for the sphere-drop
refinement study.

Surface reconstruction:
  * Identify "outer-layer" particles by their initial distance from the
    sphere centroid (top 15 %  of radial distance).
  * Build `pv.PolyData` of the outer particles in the current frame,
    call `reconstruct_surface(nbr_sz=12)`.
  * Interpolate σ_yy from the FULL particle cloud onto the surface via
    `surface.interpolate(all_particles, sharpness=2.0, radius=1.5e-3)`.

Lighting:
  * `pv.Plotter(lighting="three_lights")` for a front/fill/back rim setup.
  * `smooth_shading=True, specular=0.3, specular_power=30, ambient=0.3`
    on the surface mesh gives gentle highlights without wash-out.
  * A translucent rigid-wall plane (opacity 0.4) at y = 0.

Annotation (default):
  The PyVista montage is composed with matplotlib into the final PNG, which
  adds, at their printed sizes,
  * a time label over every cell, t = (frame index) x (frame interval), the
    interval being dt x frame_interval_steps from the run's ``meta.json`` in
    --vtk_dir (or --frame_interval_us when given);
  * a horizontal colour bar of the scalar in MPa, drawn with the SAME
    11-node linear viridis LUT that colours the surface (``_VIRIDIS``), with
    triangles at both ends because values outside the 2nd-98th percentile
    range are clipped to the end colours.
  The montage pixels are placed 1:1 (figure dpi = montage width / printed
  width), so the composition does not resample the rendering.
  ``--raw`` writes the bare montage with the frame indices as VTK labels
  (the pre-2026-09-27 output).

Usage:
  python render_sphere_surface_pyvista.py \
      --vtk_dir flow_hyperelastic_v2/artifacts/rubber_sphere_refinement/level_3 \
      --out_png flow_hyperelastic_v2/artifacts/rubber_bvp_figs/sphere_surface_sigma_yy_level3.png \
      --n_cols 4 --n_frames 16
"""
from __future__ import annotations
import argparse, glob, json, os, re
import numpy as np
import pyvista as pv


# Hand-rolled viridis LUT (matplotlib < 3.5 compat)
_VIRIDIS = np.array([
    [0.267, 0.005, 0.329], [0.283, 0.131, 0.449], [0.254, 0.265, 0.530],
    [0.207, 0.372, 0.553], [0.164, 0.471, 0.558], [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518], [0.267, 0.748, 0.441], [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.150], [0.993, 0.906, 0.144],
])


def _viridis_rgb(values, vmin, vmax):
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    idx_f = t * (len(_VIRIDIS) - 1)
    i0 = np.floor(idx_f).astype(int)
    i1 = np.clip(i0 + 1, 0, len(_VIRIDIS) - 1)
    f = (idx_f - i0)[:, None]
    rgb = _VIRIDIS[i0] * (1 - f) + _VIRIDIS[i1] * f
    return (rgb * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Legacy-VTK parser with sigma_yy support
# ─────────────────────────────────────────────────────────────────────────────
def parse_vtk_with_stress(path):
    """Parse the legacy ASCII VTK. Returns dict with `pos`, optional
    `vel`, `pres`, `J`, and whichever of `sigma_xx..tau_yz` are present."""
    with open(path) as f:
        lines = f.readlines()
    i = 0
    out = {"pos": None, "vel": None, "pres": None, "J": None,
           "sigma_xx": None, "sigma_yy": None, "sigma_zz": None,
           "tau_xy": None, "tau_xz": None, "tau_yz": None}
    n = None
    while i < len(lines):
        ln = lines[i].strip()
        m = re.match(r"POINTS\s+(\d+)\s+float", ln)
        if m:
            n = int(m.group(1))
            out["pos"] = np.array([list(map(float, lines[i + 1 + k].split()))
                                    for k in range(n)])
            i += 1 + n
            continue
        if ln.startswith("VECTORS velocity"):
            out["vel"] = np.array([list(map(float, lines[i + 1 + k].split()))
                                    for k in range(n)])
            i += 1 + n
            continue
        for scalar in ("pressure", "volume_change",
                        "sigma_xx", "sigma_yy", "sigma_zz",
                        "tau_xy", "tau_xz", "tau_yz"):
            if ln.startswith(f"SCALARS {scalar}"):
                vals = np.array([float(lines[i + 2 + k].strip()) for k in range(n)])
                key = {"pressure": "pres", "volume_change": "J"}.get(scalar, scalar)
                out[key] = vals
                i += 2 + n
                break
        else:
            i += 1
            continue
        continue
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Outer-layer + surface reconstruction
# ─────────────────────────────────────────────────────────────────────────────
def outer_layer_indices(pos0, outer_frac=0.15):
    """Return indices of particles in the outer `outer_frac` shell of the
    original sphere (by radial distance from centroid of pos0)."""
    center = pos0.mean(axis=0)
    r = np.linalg.norm(pos0 - center[None, :], axis=1)
    cutoff = np.quantile(r, 1.0 - outer_frac)
    return np.where(r >= cutoff)[0]


def _fibonacci_sphere(n_pts, R, center):
    """Sample `n_pts` uniformly on a sphere of radius `R` via the
    Fibonacci lattice (no pole singularity). Returns (n_pts, 3) points."""
    i = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_pts)            # polar angle
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i            # golden angle
    x = R * np.sin(phi) * np.cos(theta)
    y = R * np.cos(phi)
    z = R * np.sin(phi) * np.sin(theta)
    return np.column_stack([x, y, z]) + np.asarray(center)[None, :]


def _fibonacci_sphere_mesh(n_pts, R, center):
    """Build a pv.PolyData from a Fibonacci-lattice sphere using its
    convex hull as the triangulation. Well-distributed, no poles."""
    pts = _fibonacci_sphere(n_pts, R, center)
    cloud = pv.PolyData(pts)
    # Convex hull of points exactly on a sphere IS the sphere's
    # triangulation, and produces evenly-sized triangles.
    hull = cloud.delaunay_3d(alpha=0.0, progress_bar=False).extract_surface().clean()
    return hull


def _build_deformable_sphere_template(pos0, radius=None, phi_res=40, theta_res=40,
                                         outer_frac=0.2, k_neighbors=8,
                                         sigma_frac=0.08,
                                         n_fib_pts=2500):
    """Build a Fibonacci-lattice sphere mesh matching the initial particle
    cloud (no pole singularity), and precompute **Gaussian-weighted
    displacement weights** from the outer-layer particles to each sphere
    vertex.

    Returns (sphere_template, outer_global_idx, knn_idx, knn_w).
      sphere_template   : pv.PolyData
      outer_global_idx  : (M,) — indices of outer-layer particles in pos0
      knn_idx           : (V, k) — per-vertex indices INTO outer_global_idx
      knn_w             : (V, k) — Gaussian-normalised weights
    """
    from scipy.spatial import cKDTree
    center0 = pos0.mean(axis=0)
    r0 = np.linalg.norm(pos0 - center0, axis=1)
    R = float(r0.max()) if radius is None else radius

    # Fibonacci-lattice sphere has NO pole singularity (unlike pv.Sphere).
    try:
        sphere = _fibonacci_sphere_mesh(n_fib_pts, R, center0)
    except Exception:
        sphere = pv.Sphere(radius=R, center=center0,
                            theta_resolution=theta_res, phi_resolution=phi_res)
    verts = sphere.points.copy()

    # Outer-layer particles — ones the sphere skin should track.
    outer_cutoff = np.quantile(r0, 1.0 - outer_frac)
    outer_global_idx = np.where(r0 >= outer_cutoff)[0]
    outer_pos0 = pos0[outer_global_idx]

    k = min(k_neighbors, outer_pos0.shape[0])
    tree = cKDTree(outer_pos0)
    d, knn_idx = tree.query(verts, k=k)                 # (V, k), (V, k)

    # Gaussian weights with σ = sigma_frac × R
    sigma = sigma_frac * R
    knn_w = np.exp(-0.5 * (d / sigma) ** 2)
    knn_w /= knn_w.sum(axis=1, keepdims=True) + 1e-30

    return sphere, outer_global_idx, knn_idx, knn_w


def deform_sphere_from_particles(sphere_template, outer_global_idx,
                                   knn_idx, knn_w, pos_current, pos0,
                                   smooth_iter=8, smooth_relax=0.2):
    """Return a smoothly-deformed copy of `sphere_template` where each
    vertex has been moved by the Gaussian-weighted displacement of its
    k nearest outer-layer particles. Optionally Laplacian-smoothed
    afterward to polish out any small residual noise.

    Parameters mirror `_build_deformable_sphere_template`'s output.
    """
    # Gather the k nearest particle displacements for each vertex
    outer_pos0 = pos0[outer_global_idx]
    outer_pos_cur = pos_current[outer_global_idx]
    disp_knn = outer_pos_cur[knn_idx] - outer_pos0[knn_idx]   # (V, k, 3)
    # Weighted average
    disp = (knn_w[:, :, None] * disp_knn).sum(axis=1)          # (V, 3)

    new_verts = sphere_template.points + disp
    deformed = sphere_template.copy()
    deformed.points = new_verts
    if smooth_iter > 0:
        deformed = deformed.smooth(n_iter=smooth_iter,
                                      relaxation_factor=smooth_relax,
                                      feature_smoothing=False,
                                      boundary_smoothing=False)
    return deformed


def reconstruct_sphere_surface(outer_pos, all_pos=None, smooth_iter=10,
                                 smooth_relax=0.1):
    """DEPRECATED fallback surface reconstruction. Prefer the deformed-
    sphere-template pipeline driven by `_build_deformable_sphere_template`
    and `deform_sphere_from_particles` (used by `render_grid`)."""
    use_pos = all_pos if all_pos is not None else outer_pos
    pts = pv.PolyData(use_pos)
    try:
        vol = pts.delaunay_3d(alpha=0.0, progress_bar=False)
        surf = vol.extract_surface().clean()
        if smooth_iter > 0:
            surf = surf.smooth(n_iter=smooth_iter,
                                 relaxation_factor=smooth_relax)
        return surf
    except Exception:
        return pts


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────
def render_frame(ax_plotter, data, color_key,
                  vmin, vmax, wall_y, focal, distance, azimuth, elevation,
                  sphere_template, outer_global_idx, knn_idx, knn_w, pos0):
    """Render one frame with a smoothly deformed analytical sphere mesh."""
    pos = data["pos"]
    scalars = data.get(color_key)
    if scalars is None:
        return

    # Deform the sphere template by Gaussian-weighted particle displacement
    surface = deform_sphere_from_particles(sphere_template, outer_global_idx,
                                             knn_idx, knn_w, pos, pos0)

    # Interpolate σ_yy from the full particle cloud onto the deformed surface
    full = pv.PolyData(pos)
    full[color_key] = scalars
    surface = surface.interpolate(full, sharpness=2.0, radius=1.2e-3)

    # Per-vertex RGB (works around matplotlib<3.5 issues)
    if color_key in surface.point_data.keys():
        sv = np.asarray(surface[color_key])
    else:
        sv = np.zeros(surface.n_points)
    surface["rgb"] = _viridis_rgb(sv, vmin, vmax)

    ax_plotter.add_mesh(
        surface, scalars="rgb", rgb=True,
        smooth_shading=True, specular=0.4, specular_power=30, ambient=0.25,
    )

    # Rigid wall
    wall = pv.Plane(
        center=(focal[0], wall_y, focal[2]),
        direction=(0, 1, 0), i_size=1.6e-2, j_size=1.6e-2,
    )
    ax_plotter.add_mesh(wall, color="lightgray", opacity=0.4,
                         show_edges=True, edge_color="gray", line_width=0.3)

    # Camera
    az_r, el_r = np.radians(azimuth), np.radians(elevation)
    cam_pos = np.array(focal) + distance * np.array(
        [np.cos(el_r) * np.sin(az_r), np.sin(el_r),
         np.cos(el_r) * np.cos(az_r)])
    ax_plotter.camera_position = [cam_pos.tolist(), list(focal), (0, 1, 0)]


# ─────────────────────────────────────────────────────────────────────────────
# Frame-label sizing
# ─────────────────────────────────────────────────────────────────────────────
# VTK's ``add_text(font_size=...)`` is expressed in RENDER-WINDOW PIXELS, not
# in typographic points.  This montage is rendered thousands of pixels wide and
# is then scaled down by LaTeX to ``printed_width_in`` on the page, so the
# on-page size of a label is
#
#     printed_pt = ink_height_px / (figure_w_px / (printed_width_in * 72))
#
# The historical ``font_size=10`` therefore printed at ~2.8 pt — roughly a
# third of the ~7.5 pt legibility floor for a journal figure.
#
# Inverting that, and folding in the measured ratio between the value passed to
# VTK and the actual rendered ink height of a digit string, gives
#
#     font_size_px = desired_pt * px_per_pt / INK_PER_FONT_SIZE
#
# Deriving this from ``fig_w`` on every run means the labels keep the same
# PRINTED size even if the render resolution is changed later.
# NOTE the ratio depends on WHICH actor pyvista builds.  This script keeps the
# string `position` ("upper_edge"), which yields a vtkCornerAnnotation whose
# ratio is ~1.91; a tuple `position` would yield a vtkTextActor with a ratio of
# ~1.525 instead.  Calibrated by rendering "00000" over font_size 10…70 and
# measuring the ink bounding box.
INK_PER_FONT_SIZE = 1.91  # ink_height_px / font_size, vtkCornerAnnotation


def label_font_size_px(figure_w_px, printed_width_in, desired_pt):
    """VTK font_size (render px) that prints at ``desired_pt`` on the page."""
    px_per_pt = figure_w_px / (printed_width_in * 72.0)
    return max(1, int(round(desired_pt * px_per_pt / INK_PER_FONT_SIZE)))


def _frame_idx(path):
    """Frame index from a rubber-sphere-NNNNN.vtk file name."""
    stem = os.path.basename(path).replace(".vtk", "")
    return int(stem.split("-")[-1])


def frame_interval_us(vtk_dir, override_us=None):
    """(interval in microseconds, source) between consecutive output frames.

    ``override_us`` wins; otherwise the run's own ``meta.json`` in `vtk_dir`
    gives dt x frame_interval_steps, valid when its file names carry the
    frame index (``frame_index_naming``).  (None, None) when neither exists.
    """
    if override_us is not None:
        return float(override_us), "--frame_interval_us"
    meta_path = os.path.join(vtk_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if (meta.get("frame_index_naming", False)
                and "dt" in meta and "frame_interval_steps" in meta):
            return (float(meta["dt"]) * int(meta["frame_interval_steps"]) * 1e6,
                    f"{meta_path}: dt x frame_interval_steps")
    return None, None


def _viridis_lut_cmap():
    """matplotlib colormap identical to `_viridis_rgb`: linear interpolation
    between the 11 equally spaced `_VIRIDIS` nodes."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("viridis_lut11", _VIRIDIS, N=1024)


def compose_annotated(img, out_png, n_rows, n_cols, labels, vmin, vmax,
                      printed_width_in, label_pt=9.0, tick_pt=9.0,
                      cbar_label_pt=10.75, value_scale=1e-6,
                      cbar_label=r"$\sigma_{yy}$ (MPa)"):
    """Write `img` (the PyVista montage, H x W x 3 uint8) with a time label
    over each cell and a horizontal colour bar below, at printed size.

    The figure is `printed_width_in` wide and its dpi is W / printed_width_in,
    so the montage is placed pixel-for-pixel and every font size below is the
    printed point size.  Mathtext indices print at 0.7 x their base size, so
    the colour-bar label (sigma_yy) is set at 10.75 pt to keep its index at
    the 7.5 pt legibility floor; the time labels and ticks carry no index.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "Times New Roman",
                       "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
    })
    h_px, w_px = img.shape[:2]
    W = float(printed_width_in)
    dpi = w_px / W
    band_px = int(round(0.40 * dpi))     # colour bar + tick labels
    H_px = h_px + band_px
    H = H_px / dpi
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    # figimage places the montage at an integer pixel offset without
    # resampling, so its pixels are copied unchanged.
    fig.figimage(img, xo=0, yo=band_px, origin="upper", zorder=0)

    # Time labels: centred over each cell, inside the white headroom above the
    # sphere (the geometry never reaches the top ~20 % of a cell).
    for k, lab in enumerate(labels):
        r, c = divmod(k, n_cols)
        y_px = band_px + h_px * (1.0 - (r + 0.035) / n_rows)
        fig.text((c + 0.5) / n_cols, y_px / H_px, lab, ha="center", va="top",
                 fontsize=label_pt, color="black", zorder=2)

    cb_w, cb_h = 0.56, 0.10 / H
    cax = fig.add_axes([0.5 * (1.0 - cb_w), 0.24 / H, cb_w, cb_h])
    sm = ScalarMappable(norm=Normalize(vmin * value_scale, vmax * value_scale),
                        cmap=_viridis_lut_cmap())
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both",
                      extendfrac=0.04)
    cb.ax.tick_params(labelsize=tick_pt, length=2.5, width=0.6, pad=1.5)
    cb.outline.set_linewidth(0.6)
    # Label to the left of the bar, on its centre line.
    cax.text(-0.04, 0.5, cbar_label, transform=cax.transAxes, ha="right",
             va="center", fontsize=cbar_label_pt)
    # Opaque RGB PNG like the raw montage (savefig would write RGBA).
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    from PIL import Image
    Image.fromarray(rgba[..., :3].copy()).save(out_png, dpi=(dpi, dpi))
    return {"figure_in": [W, H], "dpi": dpi}


def render_grid(vtk_dir, out_png, color_by="sigma_yy", n_cols=4,
                 n_frames=16, outer_frac=0.15, frame_range=None,
                 distance_factor=1.0, printed_width_in=4.297, label_pt=9.0,
                 raw=False, interval_us=None):
    vtks = sorted(glob.glob(os.path.join(vtk_dir, "*.vtk")))
    if not vtks:
        raise FileNotFoundError(f"No .vtk files under {vtk_dir}")
    if frame_range is not None:
        # Inclusive frame-index range; selects every consecutive frame
        # whose suffix index is in [start, end]. The VTK filenames are
        # of the form rubber-sphere-NNNNN.vtk (5-digit zero-padded).
        start_idx, end_idx = frame_range
        vtks = [v for v in vtks
                if start_idx <= _frame_idx(v) <= end_idx]
        if not vtks:
            raise FileNotFoundError(
                f"No VTK files in {vtk_dir} have frame index in [{start_idx}, {end_idx}]")
    elif len(vtks) > n_frames:
        # Legacy path: subsample to n_frames evenly spaced
        idx = np.linspace(0, len(vtks) - 1, n_frames).astype(int)
        vtks = [vtks[i] for i in idx]

    frames = [parse_vtk_with_stress(v) for v in vtks]
    pos0 = frames[0]["pos"]

    # Build the sphere template ONCE from the initial particle layout
    sphere_template, outer_global_idx, knn_idx, knn_w = \
        _build_deformable_sphere_template(
            pos0, phi_res=48, theta_res=48, outer_frac=outer_frac,
            k_neighbors=10, sigma_frac=0.10)

    # Global colour range for the chosen scalar (2–98 percentile to trim
    # outliers at the single-cell level).
    all_vals = []
    for f in frames:
        if f.get(color_by) is not None:
            all_vals.append(f[color_by])
    if not all_vals:
        raise RuntimeError(f"None of the frames contain scalar {color_by}")
    combined = np.concatenate(all_vals)
    vmin = float(np.percentile(combined, 2))
    vmax = float(np.percentile(combined, 98))

    # Overall focal point / distance — use the LARGEST frame extent so the
    # fully-flattened sphere at the end of the sim still fits.
    max_xy_extent = 0.0
    for f in frames:
        extent = float(max(
            f["pos"][:, 0].max() - f["pos"][:, 0].min(),
            f["pos"][:, 2].max() - f["pos"][:, 2].min(),
        ))
        if extent > max_xy_extent:
            max_xy_extent = extent
    center0 = pos0.mean(axis=0)
    R = float(np.linalg.norm(pos0 - center0, axis=1).max())
    focal = (center0[0], 0.3 * R, center0[2])     # shifted toward wall
    # distance_factor scales the camera distance: 1.0 = legacy framing
    # (sphere fills frame at peak compression), 1.5 = ~50% zoom-out so
    # there is breathing room around all frames including the most
    # flattened pancake shape.
    distance = distance_factor * max(6.0 * R, 2.2 * max_xy_extent)

    # Plotter grid
    n_rows = int(np.ceil(len(frames) / n_cols))
    subplot_w = 520
    subplot_h = 520
    fig_w = subplot_w * n_cols
    fig_h = subplot_h * n_rows + 60

    # Frame-label size, derived from the render width so that it lands at
    # `label_pt` on the printed page (see label_font_size_px above).
    label_fs = label_font_size_px(fig_w, printed_width_in, label_pt)

    pv.set_plot_theme("document")
    plotter = pv.Plotter(shape=(n_rows, n_cols), off_screen=True,
                          window_size=(fig_w, fig_h), lighting="three lights",
                          border=False)

    for k, (data, vpath) in enumerate(zip(frames, vtks)):
        r, c = divmod(k, n_cols)
        plotter.subplot(r, c)
        render_frame(plotter, data, color_by,
                      vmin=vmin, vmax=vmax, wall_y=0.0,
                      focal=focal, distance=distance,
                      azimuth=45.0, elevation=20.0,
                      sphere_template=sphere_template,
                      outer_global_idx=outer_global_idx,
                      knn_idx=knn_idx, knn_w=knn_w,
                      pos0=pos0)
        # Per-subplot frame label (raw mode only; the annotated output draws a
        # time label with matplotlib instead).  "upper_edge" is safe here: the
        # sphere never reaches the top of its viewport (measured minimum top
        # headroom across all 12 cells = 128 px of pure white), so the enlarged
        # label still sits entirely in blank space above the geometry.
        if raw:
            label = os.path.basename(vpath).replace(".vtk", "").split("-")[-1]
            plotter.add_text(label, position="upper_edge", font_size=label_fs,
                             color="black")

    # Empty subplot slots
    for k in range(len(frames), n_rows * n_cols):
        r, c = divmod(k, n_cols)
        plotter.subplot(r, c)
        plotter.add_text("", font_size=1)

    info = {"frames": [os.path.basename(v) for v in vtks],
            "color_by": color_by, "vmin": vmin, "vmax": vmax,
            "montage_px": [fig_w, fig_h]}
    if raw:
        plotter.screenshot(out_png, transparent_background=False)
        plotter.close()
    else:
        img = plotter.screenshot(None, transparent_background=False,
                                 return_img=True)
        plotter.close()
        dt_us, dt_src = frame_interval_us(vtk_dir, interval_us)
        if dt_us is None:
            raise RuntimeError(
                f"no frame interval: {vtk_dir} has no meta.json with dt and "
                "frame_interval_steps; pass --frame_interval_us (or --raw)")
        times_us = [_frame_idx(v) * dt_us for v in vtks]
        labels = [rf"$t = {t:.4g}\,\mu$s" for t in times_us]
        info.update(compose_annotated(img, out_png, n_rows, n_cols, labels,
                                      vmin, vmax, printed_width_in,
                                      label_pt=label_pt))
        info.update({"frame_interval_us": dt_us, "frame_interval_source": dt_src,
                     "times_us": times_us})
    print(f"Saved: {out_png}  "
          f"({len(frames)} frames, color_by={color_by}, range=[{vmin:.2e}, {vmax:.2e}])")
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vtk_dir", required=True)
    p.add_argument("--out_png", required=True)
    p.add_argument("--color_by", default="sigma_yy",
                    choices=["sigma_xx", "sigma_yy", "sigma_zz",
                             "tau_xy", "tau_xz", "tau_yz", "pres", "J"])
    p.add_argument("--n_cols", type=int, default=4)
    p.add_argument("--n_frames", type=int, default=16)
    p.add_argument("--outer_frac", type=float, default=0.15,
                    help="Fraction of particles taken as the outer shell (by initial radial position).")
    p.add_argument("--frame_range", type=str, default=None,
                    help="Optional inclusive frame-index range, e.g. '0,12' to "
                         "select frames 00000..00012 by filename suffix. "
                         "When provided, this overrides --n_frames "
                         "(no subsampling).")
    p.add_argument("--distance_factor", type=float, default=1.0,
                    help="Scale the camera distance. 1.0 = legacy framing "
                         "(sphere fills frame at peak compression), 1.5 = "
                         "~50%% zoom-out for breathing room.")
    p.add_argument("--printed_width_in", type=float, default=4.297,
                    help="Width this PNG occupies on the printed page, in "
                         "inches (manuscript Fig. 11: 0.70\\textwidth = "
                         "4.297 in). Used to size the frame labels in real "
                         "points.")
    p.add_argument("--label_pt", type=float, default=9.0,
                    help="Desired printed size of the frame labels, in points.")
    p.add_argument("--frame_interval_us", type=float, default=None,
                    help="Time between output frames in microseconds for the "
                         "time labels (default: dt x frame_interval_steps "
                         "from <vtk_dir>/meta.json).")
    p.add_argument("--raw", action="store_true",
                    help="Write the bare PyVista montage with frame-index "
                         "labels and no colour bar (the pre-2026-09-27 "
                         "output).")
    p.add_argument("--info_json", default=None,
                    help="Optional path: write the render record (frames, "
                         "colour range, frame times, output size) as JSON.")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out_png) or ".", exist_ok=True)
    fr = None
    if args.frame_range is not None:
        a, b = args.frame_range.split(",")
        fr = (int(a), int(b))
    info = render_grid(args.vtk_dir, args.out_png,
                 color_by=args.color_by, n_cols=args.n_cols,
                 n_frames=args.n_frames, outer_frac=args.outer_frac,
                 frame_range=fr, distance_factor=args.distance_factor,
                 printed_width_in=args.printed_width_in,
                 label_pt=args.label_pt, raw=args.raw,
                 interval_us=args.frame_interval_us)
    if args.info_json:
        with open(args.info_json, "w") as f:
            json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
