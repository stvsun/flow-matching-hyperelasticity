"""
render_fig9.py -- Fig. 9 of the manuscript (refined Taylor bar, canonical
model G3_scratch_s2027, posterior-mean mesh) from the 21 legacy-VTK frames of
the Euler run /raid/ws2414/experiments/20260927_final/taylor/fig9_mean.

It reuses the repository renderer Mesh_based_representation/render_pyvista_3d.py
for everything that defines the picture of one frame (VTK parser, hard-coded
viridis stops, the 'taylor_side' azimuth/elevation, the translucent grey wall,
spheres-as-points, the 'document' theme and its default light kit), and adds
what that script cannot draw:

  * the camera is fitted so that the WHOLE quarter bar (wall to rear face) is
    inside every panel -- the repository preset puts the focal point at 0.3 of
    the height and cuts the top ~3 mm of the bar off in the early frames;
  * time labels t = 5 k us (frame k is written every 250 steps of 2e-8 s);
  * a colour bar in MPa for the particle field written as 'pressure', which
    the solver defines as tr(sigma)/3 (positive in tension);
  * layout: 11 + 10 panels in two rows with the colour bar in the 22nd slot,
    authored at the printed width (0.92 \\textwidth = 5.647 in), so every text
    size below is a printed point size.

Usage: python3 render_fig9.py --vtk_dir DIR --out_png PNG [--report JSON]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

REPO = "/Users/wsun/Documents/Software/MPM_integrated_solver"
sys.path.insert(0, os.path.join(REPO, "Mesh_based_representation"))
sys.path.insert(0, os.path.join(REPO, "manuscript", "figures_src"))
import render_pyvista_3d as R  # noqa: E402

import pyvista as pv  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from PIL import Image  # noqa: E402

os.environ["PATH"] = "/Library/TeX/texbin:" + os.environ.get("PATH", "")

# ── settings ────────────────────────────────────────────────────────────────
PRINT_W_IN = 5.647          # 0.92 * \textwidth (letterpaper, 3 cm margins)
DPI = 600
N_COLS = 11
VMIN_PA, VMAX_PA = -1.0e6, 1.0e6   # symmetric: 0 is the middle colour
AZ_DEG = R.CAMERA_PRESETS["taylor_side"]["azimuth"]      # 35
EL_DEG = R.CAMERA_PRESETS["taylor_side"]["elevation"]    # 20
VIEW_ANGLE_DEG = 30.0       # VTK default vertical view angle (perspective)
FILL = 0.97                 # fraction of the panel height the scene fills
SPHERE_OVER_SPACING = 0.70  # sphere diameter / particle spacing (repo: 10 px / 14.4 px)
PARTICLE_SPACING_M = 0.25e-3
SUPERSAMPLE = 3
WALL_HALF = 2.75e-3         # wall quad covers x, z in [0, 2.75] mm (quarter)
FS = 8.0                    # printed pt (floor 7.5 pt, fig_layout_checks)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_times_us(vtk_dir, n_frames):
    meta = json.load(open(os.path.join(vtk_dir, "meta.json")))
    dt = float(meta["dt"])
    n_steps = int(meta["num_steps"])
    out_interval = max(1, n_steps // 20)      # mpm_rubber_taylor_bar.py config
    t = [k * out_interval * dt * 1e6 for k in range(n_frames)]
    return t, dict(dt_s=dt, num_steps=n_steps, out_interval_steps=out_interval)


def camera_basis(az, el):
    u = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    d = -u
    right = np.cross(d, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return u, d, right, up


def project(P, C, d, right, up):
    v = P - C
    depth = v @ d
    return (v @ right) / depth, (v @ up) / depth


def fit_camera(points, aspect_hw=None):
    """Focal point and distance so that `points` fill FILL of the panel
    height, centred; returns the tangent-plane extents for the panel aspect."""
    az, el = np.radians(AZ_DEG), np.radians(EL_DEG)
    u, d, right, up = camera_basis(az, el)
    tan_h = np.tan(np.radians(VIEW_ANGLE_DEG) / 2)
    F = 0.5 * (points.min(0) + points.max(0))
    D = 3.0 * np.ptp(points, axis=0).max()
    for _ in range(200):
        C = F + D * u
        X, Y = project(points, C, d, right, up)
        xc, yc = 0.5 * (X.max() + X.min()), 0.5 * (Y.max() + Y.min())
        half_y = 0.5 * (Y.max() - Y.min())
        F = F + D * (xc * right + yc * up)
        D = D * half_y / (FILL * tan_h)
    C = F + D * u
    X, Y = project(points, C, d, right, up)
    return F, C, D, dict(x_ext=float(X.max() - X.min()), y_ext=float(Y.max() - Y.min()),
                         x_c=float(0.5 * (X.max() + X.min())),
                         y_c=float(0.5 * (Y.max() + Y.min())), tan_half=float(tan_h))


def render_frame(pos, pres, F, C, cell_px, point_px):
    pv.set_plot_theme("document")
    pl = pv.Plotter(off_screen=True, window_size=cell_px, border=False)
    cloud = pv.PolyData(pos)
    cloud["rgb"] = R.viridis_rgb(pres, VMIN_PA, VMAX_PA)
    pl.add_mesh(cloud, scalars="rgb", rgb=True, point_size=point_px,
                render_points_as_spheres=True)
    wall = pv.Plane(center=(0.5 * WALL_HALF, 0.0, 0.5 * WALL_HALF), direction=(0, 1, 0),
                    i_size=WALL_HALF, j_size=WALL_HALF)
    pl.add_mesh(wall, color="lightgray", opacity=0.3, show_edges=True,
                edge_color="gray", line_width=0.3 * SUPERSAMPLE)
    pl.camera_position = [tuple(C), tuple(F), (0.0, 1.0, 0.0)]
    pl.camera.view_angle = VIEW_ANGLE_DEG
    img = pl.screenshot(None, transparent_background=False, return_img=True)
    pl.close()
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vtk_dir", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    vtks = sorted(glob.glob(os.path.join(args.vtk_dir, "rubber-taylor-*.vtk")))
    frames = [R.parse_vtk(p) for p in vtks]
    times, tinfo = frame_times_us(args.vtk_dir, len(vtks))
    allp = np.concatenate([f[2] for f in frames])

    # scene points: every particle of every frame (+ sphere radius) and the wall
    r = 0.5 * SPHERE_OVER_SPACING * PARTICLE_SPACING_M
    P = np.concatenate([f[0] for f in frames])
    lo, hi = P.min(0) - r, P.max(0) + r
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])])
    wall = np.array([[x, 0.0, z] for x in (0.0, WALL_HALF) for z in (0.0, WALL_HALF)])
    scene = np.concatenate([P, box, wall])
    F, C, D, ext = fit_camera(scene)

    # layout (inches, printed)
    gap = 0.02
    margin = 0.025             # outer left/right margin, keeps edge labels on the canvas
    label_h = 0.17
    cell_w = (PRINT_W_IN - 2 * margin - (N_COLS - 1) * gap) / N_COLS
    # panel height from the fitted scene aspect, with 4 % side margin
    cell_h = cell_w * ext["y_ext"] / ext["x_ext"] / FILL * 0.96
    cell_h = min(cell_h, 2.4)
    n_rows = int(np.ceil((len(vtks) + 1) / N_COLS))
    fig_h = n_rows * (cell_h + label_h) + (n_rows - 1) * 0.04
    cell_px = (int(round(cell_w * DPI * SUPERSAMPLE)), int(round(cell_h * DPI * SUPERSAMPLE)))
    px_per_m = cell_px[1] / (2 * D * ext["tan_half"])      # at the focal distance
    point_px = SPHERE_OVER_SPACING * PARTICLE_SPACING_M * px_per_m
    # the scene must also fit the panel WIDTH
    x_fill = ext["x_ext"] / (2 * ext["tan_half"] * cell_px[0] / cell_px[1])

    imgs = [render_frame(f[0], f[2], F, C, cell_px, point_px) for f in frames]

    # ── compose ─────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
        "font.size": FS,
    })
    fig = plt.figure(figsize=(PRINT_W_IN, fig_h), dpi=DPI)
    fig.patch.set_facecolor("white")

    def slot_rect(k):
        row, col = divmod(k, N_COLS)
        x0 = margin + col * (cell_w + gap)
        y_top = fig_h - row * (cell_h + label_h + 0.04)
        return x0, y_top - cell_h, cell_w, cell_h

    for k, (img, t) in enumerate(zip(imgs, times)):
        x0, y0, w, h = slot_rect(k)
        ax = fig.add_axes([x0 / PRINT_W_IN, y0 / fig_h, w / PRINT_W_IN, h / fig_h])
        small = Image.fromarray(img).resize(
            (int(round(w * DPI)), int(round(h * DPI))), Image.LANCZOS)
        ax.imshow(np.asarray(small), interpolation="none", aspect="auto")
        ax.set_axis_off()
        ts = f"{t:.0f}"
        # "t =" on the first panel of each row only, so neighbouring labels
        # keep a clear gap at the 0.5 in panel pitch
        lab = rf"$t={ts}\,\mu$s" if k % N_COLS == 0 else rf"${ts}\,\mu$s"
        fig.text((x0 + 0.5 * w) / PRINT_W_IN, (y0 - 0.035) / fig_h,
                 lab, ha="center", va="top", fontsize=FS)

    # colour bar in the last slot: rotated sign words | bar | ticks,
    # quantity and unit above the bar
    x0, y0, w, h = slot_rect(len(imgs))
    cb_w, cb_h = 0.07, 0.70 * h
    cb_x = x0 + 0.17
    cb_y = y0 + 0.22
    cax = fig.add_axes([cb_x / PRINT_W_IN, cb_y / fig_h, cb_w / PRINT_W_IN, cb_h / fig_h])
    lut = R.viridis_rgb(np.linspace(VMIN_PA, VMAX_PA, 256), VMIN_PA, VMAX_PA) / 255.0
    cmap = ListedColormap(lut)
    sm = plt.cm.ScalarMappable(norm=Normalize(VMIN_PA / 1e6, VMAX_PA / 1e6), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="vertical", extend="both",
                      ticks=[-1, 0, 1], extendfrac=0.05)
    cb.ax.set_yticklabels([r"$-1$", r"$0$", r"$1$"], fontsize=FS)
    from matplotlib.ticker import FixedLocator
    cb.ax.yaxis.set_minor_locator(FixedLocator([-0.5, 0.5]))
    cb.ax.tick_params(which="major", length=2.5, width=0.5, pad=1.5)
    cb.ax.tick_params(which="minor", length=1.5, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_ticks_position("right")
    fig.text((cb_x + 0.5 * cb_w) / PRINT_W_IN, (cb_y + cb_h + 0.05) / fig_h,
             "$\\tfrac{1}{3}\\operatorname{tr}\\bm{\\sigma}$\n(MPa)",
             ha="center", va="bottom", fontsize=FS, linespacing=1.3,
             multialignment="center")
    wx = (cb_x - 0.035) / PRINT_W_IN
    fig.text(wx, (cb_y + 0.75 * cb_h) / fig_h, "tension", rotation=90,
             ha="right", va="center", fontsize=FS)
    fig.text(wx, (cb_y + 0.25 * cb_h) / fig_h, "compression", rotation=90,
             ha="right", va="center", fontsize=FS)

    rep = None
    try:
        import fig_layout_checks as L
        rep = L.json_ready(L.layout_report(fig, print_width_in=PRINT_W_IN, pad_inches=0.0))
    except Exception as e:  # report only; never blocks the render
        rep = {"error": repr(e)}

    fig.savefig(args.out_png, dpi=DPI, facecolor="white")
    plt.close(fig)
    # opaque RGB (no alpha channel -> no PDF transparency group), 600 dpi tag
    Image.open(args.out_png).convert("RGB").save(args.out_png, dpi=(DPI, DPI), optimize=True)

    below = float((allp < VMIN_PA).mean()); above = float((allp > VMAX_PA).mean())
    out = dict(
        n_frames=len(vtks), times_us=times, time_info=tinfo,
        field_range_Pa=[float(allp.min()), float(allp.max())],
        field_p2_p98_Pa=[float(np.percentile(allp, 2)), float(np.percentile(allp, 98))],
        color_range_Pa=[VMIN_PA, VMAX_PA], frac_below=below, frac_above=above,
        camera=dict(position_m=C.tolist(), focal_point_m=F.tolist(), distance_m=float(D),
                    view_up=[0, 1, 0], view_angle_deg=VIEW_ANGLE_DEG,
                    azimuth_deg=AZ_DEG, elevation_deg=EL_DEG, fill_height=FILL,
                    fill_width=float(x_fill)),
        layout=dict(print_width_in=PRINT_W_IN, fig_height_in=fig_h, dpi=DPI,
                    n_cols=N_COLS, n_rows=n_rows, cell_w_in=cell_w, cell_h_in=cell_h,
                    render_px_per_cell=list(cell_px), supersample=SUPERSAMPLE,
                    point_size_render_px=float(point_px)),
        layout_report=rep,
        png_size_px=list(Image.open(args.out_png).size),
    )
    print(json.dumps(out, indent=1, default=str))
    if args.report:
        json.dump(out, open(args.report, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
