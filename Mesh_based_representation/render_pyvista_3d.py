"""
render_pyvista_3d.py
====================
Render a directory of legacy-ASCII VTK MPM trajectory files as a 3-D grid
of PyVista plots using a fixed camera pose, and save the composite figure
as a single PNG.

The legacy VTK written by `mpm_models_3d_hyperelastic._output_vtk` does not
declare a DATASET type that PyVista auto-detects, so we parse the ASCII
header manually, pull `POINTS`, `VECTORS velocity`, and `SCALARS pressure`,
and build a `pv.PolyData` point cloud per frame.

Usage:
  python render_pyvista_3d.py \
      --vtk_dir flow_hyperelastic_v2/artifacts/rubber_bvp_vtk_refined/taylor_sample_000 \
      --out_png flow_hyperelastic_v2/artifacts/rubber_bvp_figs/taylor_000_pyvista_3d.png \
      --color_by pressure --n_cols 7 --wall_y 0.0 \
      --camera_preset taylor_side
"""
from __future__ import annotations
import argparse, glob, os, re
import numpy as np
import pyvista as pv


# ─────────────────────────────────────────────────────────────────────────────
# Hard-coded viridis stops (avoids matplotlib<3.5 dependency)
# ─────────────────────────────────────────────────────────────────────────────
_VIRIDIS_STOPS = np.array([
    [0.267, 0.005, 0.329],
    [0.283, 0.131, 0.449],
    [0.254, 0.265, 0.530],
    [0.207, 0.372, 0.553],
    [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518],
    [0.267, 0.748, 0.441],
    [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.150],
    [0.993, 0.906, 0.144],
])


def viridis_rgb(values, vmin, vmax):
    """Per-point RGB uint8 (N, 3) from hard-coded viridis stops."""
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    stops = _VIRIDIS_STOPS
    idx_f = t * (len(stops) - 1)
    i0 = np.floor(idx_f).astype(int)
    i1 = np.clip(i0 + 1, 0, len(stops) - 1)
    frac = (idx_f - i0)[:, None]
    rgb = stops[i0] * (1 - frac) + stops[i1] * frac
    return (rgb * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Legacy-VTK parser (same scheme as `vtk_to_animation_grid.py`)
# ─────────────────────────────────────────────────────────────────────────────
def parse_vtk(path):
    with open(path) as f:
        lines = f.readlines()
    i = 0
    pos, vel, pres, J = None, None, None, None
    while i < len(lines):
        line = lines[i].strip()
        m = re.match(r"POINTS\s+(\d+)\s+float", line)
        if m:
            n = int(m.group(1))
            pos = np.array([list(map(float, lines[i + 1 + k].split()))
                             for k in range(n)])
            i += 1 + n
            continue
        if line.startswith("VECTORS velocity"):
            n = len(pos)
            vel = np.array([list(map(float, lines[i + 1 + k].split()))
                             for k in range(n)])
            i += 1 + n
            continue
        if line.startswith("SCALARS pressure"):
            n = len(pos)
            pres = np.array([float(lines[i + 2 + k].strip()) for k in range(n)])
            i += 2 + n
            continue
        if line.startswith("SCALARS volume_change"):
            n = len(pos)
            J = np.array([float(lines[i + 2 + k].strip()) for k in range(n)])
            i += 2 + n
            continue
        i += 1
    return pos, vel, pres, J


# ─────────────────────────────────────────────────────────────────────────────
# Camera presets (azimuth, elevation, zoom)
# ─────────────────────────────────────────────────────────────────────────────
CAMERA_PRESETS = {
    # Perspective view from front-right, looking slightly down at the wall.
    # Good for the elongated Taylor bar (axis along y).
    "taylor_side": {
        "azimuth": 35.0,
        "elevation": 20.0,
        "zoom": 1.3,
        "focal_offset_y_frac": 0.3,  # center slightly above wall
    },
    # Three-quarter view for the sphere drop.
    "sphere_3q": {
        "azimuth": 45.0,
        "elevation": 25.0,
        "zoom": 1.5,
        "focal_offset_y_frac": 0.5,
    },
}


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
# NOTE the ratio depends on WHICH actor pyvista builds.  This script passes a
# tuple `position`, which yields a vtkTextActor (ratio ~1.525); a string
# `position` ("upper_edge", …) would yield a vtkCornerAnnotation, whose ratio is
# ~1.91 instead.  Both were calibrated by rendering "00000" over font_size
# 10…70 and measuring the ink bounding box; using the wrong one costs ~25% of
# the label height.
#
# Deriving this from ``figure_w`` on every run means the labels keep the same
# PRINTED size even if the render resolution is changed later.
INK_PER_FONT_SIZE_ACTOR = 1.525   # ink_height_px / font_size, vtkTextActor


def label_font_size_px(figure_w_px, printed_width_in, desired_pt,
                        ink_per_font_size=INK_PER_FONT_SIZE_ACTOR):
    """VTK font_size (render px) that prints at ``desired_pt`` on the page."""
    px_per_pt = figure_w_px / (printed_width_in * 72.0)
    return max(1, int(round(desired_pt * px_per_pt / ink_per_font_size)))


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────
def render_grid(vtk_dir, out_png, color_by="pressure", n_cols=7,
                 wall_y=0.0, camera_preset="taylor_side", point_size=10.0,
                 figure_w=2800, figure_h=None, n_frames=None,
                 printed_width_in=5.647, label_pt=9.0):
    vtks = sorted(glob.glob(os.path.join(vtk_dir, "*.vtk")))
    if not vtks:
        raise FileNotFoundError(f"No .vtk files under {vtk_dir}")
    if n_frames:
        vtks = vtks[:n_frames]
    n_rows = int(np.ceil(len(vtks) / n_cols))

    # First pass: parse all frames and find bounding box + color range.
    data = []
    x_all, y_all, z_all, c_all = [], [], [], []
    for p in vtks:
        pos, vel, pres, J = parse_vtk(p)
        data.append((pos, vel, pres, J, os.path.basename(p)))
        x_all.append(pos[:, 0]); y_all.append(pos[:, 1]); z_all.append(pos[:, 2])
        if color_by == "pressure" and pres is not None:
            c_all.append(pres)
        elif color_by == "J" and J is not None:
            c_all.append(J)
        elif color_by == "speed" and vel is not None:
            c_all.append(np.linalg.norm(vel, axis=1))
        else:
            c_all.append(pos[:, 1])  # fallback: y
    x_all = np.concatenate(x_all); y_all = np.concatenate(y_all); z_all = np.concatenate(z_all)
    c_all_vec = np.concatenate(c_all)
    # Clip outlier pressures (some particles hit K*(J-1) extremes post-impact).
    c_min = float(np.percentile(c_all_vec, 2))
    c_max = float(np.percentile(c_all_vec, 98))

    # Shared camera params.
    preset = CAMERA_PRESETS.get(camera_preset, CAMERA_PRESETS["taylor_side"])
    x_lim = (x_all.min(), x_all.max() + 1e-9)
    y_lim = (min(0.0, y_all.min()), y_all.max() + 1e-9)
    z_lim = (z_all.min(), z_all.max() + 1e-9)
    dx = x_lim[1] - x_lim[0]
    dy = y_lim[1] - y_lim[0]
    dz = z_lim[1] - z_lim[0]
    focal_point = np.array([
        0.5 * (x_lim[0] + x_lim[1]),
        y_lim[0] + preset["focal_offset_y_frac"] * dy,
        0.5 * (z_lim[0] + z_lim[1]),
    ])
    max_extent = max(dx, dy, dz)

    # Distance chosen so that preset["zoom"] gives a comfortable fill.
    dist = max_extent / preset["zoom"] * 2.5
    az = np.radians(preset["azimuth"])
    el = np.radians(preset["elevation"])
    cam_pos = focal_point + dist * np.array([
        np.cos(el) * np.sin(az),
        np.sin(el),
        np.cos(el) * np.cos(az),
    ])

    # Decide figure dimensions.
    subplot_w = figure_w // n_cols
    # Taylor bar is tall (10:1 aspect) — allow taller subplots.
    aspect = 2.2 if camera_preset == "taylor_side" else 1.0
    subplot_h = int(subplot_w * aspect)
    if figure_h is None:
        figure_h = subplot_h * n_rows + 80

    # Frame-label size and placement.  Both depend on the camera preset:
    #
    #   * taylor_side — the top of the bar reaches the very top of every
    #     subplot viewport (measured top headroom = 0 px in all 21 cells), so a
    #     label at "upper_edge" is drawn directly ON the green spheres.  The
    #     band below the wall plane is blank in every frame (measured: the
    #     bottom ~137 px of each 907 px viewport is pure white in all cells),
    #     so the label goes there, centred, as a vtkTextActor.
    #
    #   * every other preset (e.g. sphere_3q) — the body fills the viewport in
    #     both directions, so there is no blank band to move the label into.
    #     It stays at the top, but gets an opaque white backing box so the
    #     digits stay readable instead of being lost in the particles.
    #
    # Either way the label is a vtkTextActor placed in normalised viewport
    # coords, so a single ink-height ratio applies.
    label_at_bottom = (camera_preset == "taylor_side")
    label_fs = label_font_size_px(figure_w, printed_width_in, label_pt,
                                   INK_PER_FONT_SIZE_ACTOR)
    # `position` is the text's BOTTOM edge, so the top placement has to leave a
    # full ink height (plus a little padding) below the viewport ceiling or the
    # digits are clipped off.  Derive it from the real viewport height rather
    # than hard-coding a fraction, so it survives a resolution change.
    subplot_h_px = figure_h / n_rows
    label_ink_px = label_fs * INK_PER_FONT_SIZE_ACTOR
    label_y_frac = (0.045 if label_at_bottom
                    else 1.0 - (label_ink_px + 0.25 * label_ink_px) / subplot_h_px)

    # PyVista off-screen plotter with grid of subplots.
    pv.set_plot_theme("document")
    plotter = pv.Plotter(
        shape=(n_rows, n_cols), off_screen=True,
        window_size=(figure_w, figure_h),
        border=False,
    )

    for k, (pos, vel, pres, J, fname) in enumerate(data):
        r, cc = divmod(k, n_cols)
        plotter.subplot(r, cc)

        # Build point cloud + per-point RGB via hand-rolled viridis
        cloud = pv.PolyData(pos)
        if color_by == "pressure" and pres is not None:
            svals = pres
        elif color_by == "J" and J is not None:
            svals = J
        elif color_by == "speed" and vel is not None:
            svals = np.linalg.norm(vel, axis=1)
        else:
            svals = pos[:, 1]
        rgb = viridis_rgb(svals, c_min, c_max)
        cloud["rgb"] = rgb
        plotter.add_mesh(
            cloud, scalars="rgb", rgb=True,
            point_size=point_size, render_points_as_spheres=True,
        )

        # Rigid wall (thin quad at y=wall_y)
        wall = pv.Plane(
            center=(focal_point[0], wall_y, focal_point[2]),
            direction=(0, 1, 0),
            i_size=1.2 * dx, j_size=1.2 * dz,
        )
        plotter.add_mesh(wall, color="lightgray", opacity=0.3, show_edges=True,
                         edge_color="gray", line_width=0.3)

        # Camera
        plotter.camera_position = [cam_pos.tolist(), focal_point.tolist(),
                                    (0.0, 1.0, 0.0)]

        # Per-subplot frame label (see the placement note above).  Normalised
        # viewport coords (origin at the subplot's lower-left) keep the bottom
        # placement correct at any render resolution.
        label = fname.replace(".vtk", "").split("-")[-1]
        actor = plotter.add_text(
            label, font_size=label_fs, position=(0.5, label_y_frac),
            viewport=True, color="black", shadow=False,
        )
        tprop = actor.GetTextProperty()
        tprop.SetJustificationToCentered()
        if not label_at_bottom:
            # No blank band under this camera — back the digits with an opaque
            # white box so they read against the particle cloud.
            tprop.SetBackgroundColor(1.0, 1.0, 1.0)
            tprop.SetBackgroundOpacity(1.0)

    # Hide axes for remaining empty cells
    for k in range(len(data), n_rows * n_cols):
        r, cc = divmod(k, n_cols)
        plotter.subplot(r, cc)
        plotter.add_text("", font_size=1)

    plotter.screenshot(out_png, transparent_background=False)
    plotter.close()
    print(f"Saved: {out_png}  "
          f"({len(data)} frames, color={color_by}, preset={camera_preset})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vtk_dir", required=True)
    p.add_argument("--out_png", required=True)
    p.add_argument("--color_by", default="pressure",
                    choices=["J", "pressure", "speed"])
    p.add_argument("--n_cols", type=int, default=7)
    p.add_argument("--wall_y", type=float, default=0.0)
    p.add_argument("--camera_preset", default="taylor_side",
                    choices=list(CAMERA_PRESETS.keys()))
    p.add_argument("--point_size", type=float, default=10.0)
    p.add_argument("--n_frames", type=int, default=None)
    p.add_argument("--printed_width_in", type=float, default=5.647,
                    help="Width this PNG occupies on the printed page, in "
                         "inches (manuscript Fig. 9: 0.92\\textwidth = 5.647 in). "
                         "Used to size the frame labels in real points.")
    p.add_argument("--label_pt", type=float, default=9.0,
                    help="Desired printed size of the frame labels, in points.")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out_png) or ".", exist_ok=True)
    render_grid(args.vtk_dir, args.out_png,
                 color_by=args.color_by, n_cols=args.n_cols,
                 wall_y=args.wall_y, camera_preset=args.camera_preset,
                 point_size=args.point_size, n_frames=args.n_frames,
                 printed_width_in=args.printed_width_in,
                 label_pt=args.label_pt)


if __name__ == "__main__":
    main()
