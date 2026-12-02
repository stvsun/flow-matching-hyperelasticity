#!/usr/bin/env python3
"""Numerical check of Proposition 2 in log-stretch coordinates (decision Q13,
option B) on a production grid, with the production triangulation.

  python prop2_verify.py --src REPO --db DB --out OUT [--ens ENSDIR] [--mpm]

--src   repository root (or a git-archive snapshot); the modules
        grid_triangulation, mesh_output, mpm_adapter_principal are imported from
        <src>/flow_hyperelastic_v2/flow_hyperelastic
--db    hyperelastic_db.npz, a directory containing it, or a small npz with the
        keys I1_grid (lambda1 axis), I2_grid (lambda3 axis), admissibility_mask.
        The grid axes are read from it (never assumed).
--ens   exported ensemble directory (sample_mean.npz, sample_*.npz; schema v2,
        coords log_stretch); optional
--mpm   also run the MPM adapter check near the uniaxial / equibiaxial rays

Checks (prop2_logBE.analyse_mesh): exact laws (neo-Hookean, Mooney-Rivlin,
Ogden 1972) on the grid, meshed in (ln l1, ln l3) with the grid_bs
triangulation; face gradients, vertex-averaged gradients (area weights of
eq. mesh:vertgrad and the unweighted mean of the implementation) and the
interpolated field g at a barycentric lattice of points in every triangle.
Writes OUT/prop2_verify.json and OUT/prop2_verify_tables.md.
CPU only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prop2_logBE as pb  # noqa: E402


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_grid(db):
    path = db
    if os.path.isdir(db):
        path = os.path.join(db, "hyperelastic_db.npz")
    with np.load(path, allow_pickle=False) as d:
        ax1 = np.array(d["I1_grid"], dtype=np.float64)
        ax3 = np.array(d["I2_grid"], dtype=np.float64)
        mask = np.array(d["admissibility_mask"], dtype=bool)
        rep = str(d["representation"]) if "representation" in d.files else "principal_stretch"
    if rep != "principal_stretch":
        raise ValueError("%s: representation %r, expected principal_stretch" % (path, rep))
    if mask.shape != (len(ax1), len(ax3)):
        raise ValueError("mask shape %s does not match axes (%d, %d)" % (mask.shape, len(ax1), len(ax3)))
    X1, X3 = np.meshgrid(ax1, ax3, indexing="ij")
    pts = np.column_stack([X1[mask], X3[mask]])
    return {"path": os.path.abspath(path), "ax1": ax1, "ax3": ax3, "mask": mask,
            "xi": np.log(pts), "lam": pts}


def grid_summary(G):
    ax1, ax3 = G["ax1"], G["ax3"]
    d1, d3 = np.diff(np.log(ax1)), np.diff(np.log(ax3))
    return {"N1": int(len(ax1)), "N3": int(len(ax3)), "n_admissible": int(G["mask"].sum()),
            "lambda1_range": [float(ax1[0]), float(ax1[-1])], "lambda3_range": [float(ax3[0]), float(ax3[-1])],
            "h_ln1_range": [float(d1.min()), float(d1.max())], "h_ln3_range": [float(d3.min()), float(d3.max())],
            "lambda1_has_1": bool(np.any(np.abs(ax1 - 1.0) < 1e-12)),
            "lambda3_has_1": bool(np.any(np.abs(ax3 - 1.0) < 1e-12))}


def run_exact(G, tri_S, laws, weights_list, m_sub):
    res = {}
    for law in laws:
        w = pb.law_energy(law, G["xi"])
        res[law] = {}
        for wts in weights_list:
            out, _ = pb.analyse_mesh(G["xi"], tri_S, w, weights=wts, m_sub=m_sub,
                                     exact=lambda X, law=law: pb.law_gradient(law, X))
            res[law][wts] = out
    return res


def load_member(path):
    with np.load(path, allow_pickle=False) as d:
        V = np.array(d["vertices"], dtype=np.float64)
        F = np.array(d["faces"], dtype=np.int64)
        coords = str(d["coords"]) if "coords" in d.files else "stretch"
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
    return V, F, coords, meta


def patch_taper_check(xi, W, meta):
    """Sign of W_gen - W_ref on the taper annulus of the reference-state patch,
    recovered from the stored W = (1 - phi) W_gen + phi W_ref."""
    info = meta.get("reference_patch_info") or {}
    if not info or info.get("model") not in ("mooney", "nh"):
        return None
    r_in, r_out = info["radii"]
    c2 = float(info.get("c2", 0.0)) if info["model"] == "mooney" else 0.0
    l1, l3 = np.exp(xi[:, 0]), np.exp(xi[:, 1])
    l2 = 1.0 / (l1 * l3)
    j1 = l1 ** 2 + l2 ** 2 + l3 ** 2 - 3.0
    j2 = l1 ** -2 + l2 ** -2 + l3 ** -2 - 3.0
    Wref = (0.5 - c2) * j1 + c2 * j2
    r = np.sqrt(xi[:, 0] ** 2 + xi[:, 1] ** 2 + (xi[:, 0] + xi[:, 1]) ** 2)
    ann = (r > r_in) & (r < r_out)
    d = W - Wref
    return {"model": info["model"], "c2": c2, "radii": [r_in, r_out], "n_annulus_vertices": int(ann.sum()),
            "n_annulus_W_below_ref": int((ann & (d < 0)).sum()),
            "min_(W-Wref)_annulus": float(d[ann].min()) if ann.any() else None}


def run_ensemble(ens, G, tri_S, weights_list, m_sub, max_members):
    files = sorted(glob.glob(os.path.join(ens, "sample_[0-9]*.npz")))[:max_members]
    mean = os.path.join(ens, "sample_mean.npz")
    paths = ([mean] if os.path.exists(mean) else []) + files
    out = {"dir": os.path.abspath(ens), "members": {}}
    for p in paths:
        V, F, coords, meta = load_member(p)
        if coords != "log_stretch":
            raise ValueError("%s: coords %r, expected log_stretch" % (p, coords))
        same_pts = V.shape[0] == len(G["xi"]) and np.allclose(V[:, :2], G["xi"], atol=1e-12, rtol=0)
        same_faces = (F.shape == tri_S.shape and np.array_equal(
            np.sort(np.sort(F, axis=1), axis=0), np.sort(np.sort(tri_S, axis=1), axis=0)))
        faces_sorted_equal = bool(same_faces)
        entry = {"file": os.path.basename(p), "sha256": _sha256(p), "vertices_match_db_grid": bool(same_pts),
                 "stored_faces_equal_grid_bs": faces_sorted_equal,
                 "triangulation_meta": meta.get("triangulation"),
                 "patch_taper": patch_taper_check(V[:, :2], V[:, 2], meta)}
        for wts in weights_list:
            res, _ = pb.analyse_mesh(V[:, :2], tri_S, V[:, 2], weights=wts, m_sub=m_sub)
            entry[wts] = res
        out["members"][os.path.basename(p)] = entry
    return out


# ---------------------------------------------------------------------------
# MPM adapter check
# ---------------------------------------------------------------------------

def _principal_states(kind, Lams, deltas):
    """Isochoric stretch triples (l_x, l_y, l_z) near a ray of the ordered
    sector: 'uniaxial' (l_y / l_z = 1 + delta), 'equibiaxial'
    (l_x / l_y = 1 + delta), 'pure_shear' (interior, delta ignored)."""
    rows = []
    for L in Lams:
        for d in deltas:
            if kind == "uniaxial":
                ly = np.sqrt((1.0 + d) / L)
                rows.append((L, ly, ly / (1.0 + d), d))
            elif kind == "equibiaxial":
                ly = L / (1.0 + d)
                rows.append((L, ly, 1.0 / (L * ly), d))
            else:
                rows.append((L, 1.0, 1.0 / L, d))
    return np.array(rows)


def run_mpm(src_mod, vertices, label, tol_deg=1e-2, lam_ranges=None):
    sys.path.insert(0, src_mod)
    from mesh_output import ConstitutiveMeshModel
    from mpm_adapter_principal import FlowGeneratedMPMModelPrincipal
    faces = np.zeros((0, 3), dtype=np.int64)
    res = {"label": label, "degenerate_tol": tol_deg}
    deltas = np.array([0.0, 1e-4, 1e-3, 2.5e-3, 5e-3, 7.5e-3, 1e-2, 1.5e-2, 2e-2, 5e-2, 1e-1])
    lam_ranges = lam_ranges or {"uniaxial": (1.02, 5.0), "equibiaxial": (1.02, 3.2), "pure_shear": (1.02, 5.0)}
    for kind in ("uniaxial", "equibiaxial", "pure_shear"):
        lo, hi = lam_ranges[kind]
        Lams = np.exp(np.linspace(np.log(lo), np.log(hi), 80))
        st = _principal_states(kind, Lams, deltas if kind != "pure_shear" else [0.0])
        lam = st[:, :3]
        F = np.zeros((len(st), 3, 3))
        F[:, 0, 0], F[:, 1, 1], F[:, 2, 2] = lam[:, 0], lam[:, 1], lam[:, 2]
        kres = {"n_states": int(len(st))}
        # raw mesh gradient at the ordered query point: BE of the ordered sector is G1 >= 0 >= G3
        cmm_q = ConstitutiveMeshModel(vertices, faces, mu0=1.0, out_of_hull="extrapolate",
                                      coords="log_stretch", triangulation="grid_bs")
        ls = np.sort(lam, axis=1)
        _, g1, g3 = cmm_q.query_aux(np.log(ls[:, 2]), np.log(ls[:, 0]))
        S = np.maximum(np.abs(g1) + np.abs(g3), 1e-300)
        l_mid_eq_min = np.abs(ls[:, 1] - ls[:, 0]) <= 1e-14 * ls[:, 1]
        l_max_eq_mid = np.abs(ls[:, 2] - ls[:, 1]) <= 1e-14 * ls[:, 2]
        viol_g = np.maximum(np.where(l_max_eq_mid, 0.0, -g1), np.where(l_mid_eq_min, 0.0, g3)) / S
        # on a ray the enlarged cone: l2 = l3 -> G1 >= 0, G1 - G3 >= 0 ; l1 = l2 -> G3 <= 0, G1 - G3 >= 0
        viol_g = np.maximum(viol_g, np.maximum(0.0, -(g1 - g3)) / S)
        kres["g_violation_rel>1e-12"] = int((viol_g > 1e-12).sum())
        kres["g_violation_rel>1e-3"] = int((viol_g > 1e-3).sum())
        for mode, tol in (("blend_triple", tol_deg), ("no_blend", 0.0)):
            cmm = ConstitutiveMeshModel(vertices, faces, mu0=1.0, out_of_hull="extrapolate",
                                        coords="log_stretch", triangulation="grid_bs")
            ad = FlowGeneratedMPMModelPrincipal(cmm, K=1.0e3, isochoric=True, degenerate_tol=tol,
                                                coords="log_stretch", blend="triple")
            sig = ad.cauchy_stress_batch(F)
            d = np.stack([sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2]], axis=1)
            scale = np.maximum(np.max(d, axis=1) - np.min(d, axis=1), 1e-300)
            worst = np.zeros(len(st))
            for i, j in ((0, 1), (1, 2), (0, 2)):
                dl = lam[:, i] - lam[:, j]
                prod = (d[:, i] - d[:, j]) * np.sign(dl)
                prod = np.where(np.abs(dl) <= 1e-14 * np.maximum(lam[:, i], lam[:, j]), 0.0, prod)
                worst = np.minimum(worst, prod / scale)
            offd = np.abs(sig[:, 1, 2]) + np.abs(sig[:, 0, 1]) + np.abs(sig[:, 0, 2])
            deg = st[:, 3] == 0.0
            m = {"BE_violation_rel>1e-12": int((worst < -1e-12).sum()),
                 "BE_violation_rel>1e-3": int((worst < -1e-3).sum()),
                 "worst_rel": float(worst.min())}
            if kind != "pure_shear":
                pair = (1, 2) if kind == "uniaxial" else (0, 1)
                leak = (np.abs(d[:, pair[0]] - d[:, pair[1]]) + 2 * np.abs(sig[:, pair[0], pair[1]])) / scale
                m["degenerate_pair_leak_rel_at_delta0_max"] = float(leak[deg].max())
                m["offdiag_rel_at_delta0_max"] = float((offd / scale)[deg].max())
                viol_by_delta = {}
                for dv in np.unique(st[:, 3]):
                    sel = st[:, 3] == dv
                    viol_by_delta["%g" % dv] = int((worst[sel] < -1e-12).sum())
                m["violations_by_delta(rel>1e-12)"] = viol_by_delta
            kres[mode] = m
        res[kind] = kres
    return res


def md_tables(report):
    lines = ["# Proposition 2 (log-stretch BE): verification tables", "",
             "Generated by prop2_verify.py; see prop2_verify.json for every count.", ""]
    g = report["grid"]
    lines += ["Grid: %s; %d x %d, %d admissible nodes; lambda1 %s, lambda3 %s; h(ln l1) %.4f-%.4f, h(ln l3) %.4f-%.4f."
              % (report["db"]["path"], g["N1"], g["N3"], g["n_admissible"], g["lambda1_range"], g["lambda3_range"],
                 g["h_ln1_range"][0], g["h_ln1_range"][1], g["h_ln3_range"][0], g["h_ln3_range"][1]), ""]
    t = report["triangulation"]
    lines += ["Triangulation: %s, %d triangles, n_flipped %d, n_pruned %d, sliver ratio %.3g." %
              (t["rule"], t["n_simplices"], t["n_flipped"], t["n_pruned"], t["sliver_ratio"]), ""]

    def row(name, wts, o):
        fg = o["face_gradient"]
        vg = o["vertex_gradient"]
        ig = o["interpolated_g"]
        a, b = "rel>%g" % o["rel_tols"][0], "rel>%g" % o["rel_tols"][-1]
        return ("| %s | %s | %d / %d | %d / %d | %d | %d / %d | %d | %d / %d | %d | %d / %d | %s |" % (
            name, wts,
            fg[a]["faces_in_one_closed_sector"], fg[b]["faces_in_one_closed_sector"],
            fg[a]["faces_straddling"], fg[b]["faces_straddling"], fg["n_faces_straddling"],
            vg[a]["all"], vg[b]["all"], vg[a]["star_regular (Prop. (a): must be 0)"],
            ig[a]["faces"], ig[b]["faces"], ig[a]["faces_hyp (Prop. (b): must be 0)"],
            o["hypothesis_b"]["n_faces"], o["n_faces"],
            ("%.2f" % ig[a]["dist_to_line_over_h"]["max"]) if "dist_to_line_over_h" in ig[a] else "-"))

    hdr = ["| surface | vertex weights | face grad. viol., in one sector (1e-12 / 1e-3) | face grad. viol., straddling (1e-12 / 1e-3) | straddling faces | vertex viol. (1e-12 / 1e-3) | vertex viol., star regular [Prop (a)] | g viol. faces (1e-12 / 1e-3) | g viol. on hyp. faces [Prop (b)] | hyp. faces / all | max dist/h of g viol. |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += ["## Exact laws", ""] + hdr
    for law, by_w in report["exact"].items():
        for wts, o in by_w.items():
            lines.append(row(law, wts, o))
    if report.get("ensemble"):
        lines += ["", "## Ensemble (%s)" % report["ensemble"]["dir"], ""] + hdr
        for name, e in report["ensemble"]["members"].items():
            for wts in report["weights"]:
                lines.append(row(name, wts, e[wts]))
    # rays (Prop. (c)) and the ordered sector
    lines += ["", "## Rays (g on the six rays, enlarged cone) and the ordered sector l1 >= l2 >= l3", "",
              "| surface | weights | on-ray viol. uniaxial / equibiaxial / other four (rel>1e-12) | Prop (c) violations (must be 0) | ordered sector: g viol. points / faces (rel>1e-12) | ordered: max dist/h | ordered: max rel | ordered: nearest ray (l1=l2 / l3=l2) |",
              "|---|---|---|---|---|---|---|---|"]

    def ray_row(name, wts, o):
        rr = o["rays"]
        keys = list(rr)
        uni = rr[keys[0]].get("viol_rel>1e-12", 0)
        eq = rr[keys[1]].get("viol_rel>1e-12", 0)
        oth = sum(rr[k].get("viol_rel>1e-12", 0) for k in keys[2:])
        pc = sum(rr[k].get("viol_on_hyp_c (Prop. (c): must be 0)", 0) for k in keys)
        ig = o["interpolated_g"]["rel>%g" % o["rel_tols"][0]]
        near = ig.get("ordered_nearest_line", {})
        return "| %s | %s | %d / %d / %d | %d | %d / %d | %s | %s | %s |" % (
            name, wts, uni, eq, oth, pc, ig["points_ordered_sector"], ig["faces_ordered_sector"],
            ("%.3f" % ig["ordered_dist_to_line_over_h_max"]) if "ordered_dist_to_line_over_h_max" in ig else "-",
            ("%.4f" % ig["ordered_max_rel"]) if "ordered_max_rel" in ig else "-",
            ("%d / %d" % (near.get("l1=l2", 0), near.get("l3=l2", 0))) if near else "-")
    for law, by_w in report["exact"].items():
        for wts, o in by_w.items():
            lines.append(ray_row(law, wts, o))
    if report.get("ensemble"):
        for name, e in report["ensemble"]["members"].items():
            for wts in report["weights"]:
                lines.append(ray_row(name, wts, e[wts]))
    if report.get("mpm"):
        lines += ["", "## MPM adapter (degenerate_tol %g), BE of the principal stresses" % report["mpm_tol"], "",
                  "| mesh | path | states | raw g viol. (1e-12 / 1e-3) | blend: BE viol. (1e-12 / 1e-3) | no blend: BE viol. (1e-12 / 1e-3) | blend: leak at delta=0 | no blend: leak at delta=0 |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, r in report["mpm"].items():
            for kind in ("uniaxial", "equibiaxial", "pure_shear"):
                k = r[kind]
                bl, nb = k["blend_triple"], k["no_blend"]
                lines.append("| %s | %s | %d | %d / %d | %d / %d | %d / %d | %s | %s |" % (
                    label, kind, k["n_states"], k["g_violation_rel>1e-12"], k["g_violation_rel>1e-3"],
                    bl["BE_violation_rel>1e-12"], bl["BE_violation_rel>1e-3"],
                    nb["BE_violation_rel>1e-12"], nb["BE_violation_rel>1e-3"],
                    ("%.2e" % bl["degenerate_pair_leak_rel_at_delta0_max"]) if kind != "pure_shear" else "-",
                    ("%.2e" % nb["degenerate_pair_leak_rel_at_delta0_max"]) if kind != "pure_shear" else "-"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="repository root or snapshot")
    ap.add_argument("--db", required=True, help="database npz / directory (grid axes + mask)")
    ap.add_argument("--ens", default=None, help="exported ensemble directory (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--laws", default=",".join(pb.LAWS))
    ap.add_argument("--weights", default="area,count")
    ap.add_argument("--m_sub", type=int, default=6, help="barycentric lattice subdivisions per triangle")
    ap.add_argument("--max_members", type=int, default=20)
    ap.add_argument("--mpm", action="store_true")
    ap.add_argument("--mpm_tol", type=float, default=1e-2)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)

    t0 = time.time()
    mod = os.path.join(os.path.abspath(args.src), "flow_hyperelastic")
    if not os.path.isdir(mod):
        mod = os.path.join(os.path.abspath(args.src), "flow_hyperelastic_v2", "flow_hyperelastic")
    if not os.path.isdir(mod):
        raise SystemExit("--src: %s not found" % mod)
    sys.path.insert(0, mod)
    import scipy
    from grid_triangulation import triangulate

    G = load_grid(args.db)
    tri = triangulate(G["xi"], "grid_bs")
    S = np.asarray(tri.simplices, dtype=np.int64)
    weights = [w for w in args.weights.split(",") if w]
    laws = [l for l in args.laws.split(",") if l]
    report = {"label": args.label, "db": {"path": G["path"]}, "grid": grid_summary(G),
              "triangulation": tri.info(), "weights": weights,
              "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                      "host": platform.node(), "src": os.path.abspath(args.src)}}
    try:
        report["db"]["sha256"] = _sha256(G["path"])
    except OSError:
        pass

    # the implementation's vertex gradients equal the unweighted mean (check once on NH)
    from mesh_output import ConstitutiveMeshModel
    w_nh = pb.law_energy("neo_hookean", G["xi"])
    cmm = ConstitutiveMeshModel(np.column_stack([G["xi"], w_nh]), np.zeros((0, 3), dtype=np.int64),
                                mu0=1.0, coords="log_stretch", triangulation="grid_bs")
    a_f, area = pb.face_gradients(G["xi"], S, w_nh)
    same_S = np.array_equal(np.asarray(cmm.tri.simplices, dtype=np.int64), S)
    cnt = pb.vertex_gradients(S, a_f, area, len(G["xi"]), "count")
    ar = pb.vertex_gradients(S, a_f, area, len(G["xi"]), "area")
    impl = np.column_stack([cmm.vtx_dW_dI1, cmm.vtx_dW_dI2])
    report["implementation_vertex_gradients"] = {
        "same_triangles_as_ConstitutiveMeshModel": bool(same_S),
        "max_abs_diff_vs_count_mean": float(np.abs(impl - cnt).max()),
        "max_abs_diff_vs_area_mean": float(np.abs(impl - ar).max()),
        "max_rel_diff_area_vs_count_NH": float((np.linalg.norm(ar - cnt, axis=1) /
                                                np.maximum(np.linalg.norm(cnt, axis=1), 1e-12)).max())}

    report["exact"] = run_exact(G, S, laws, weights, args.m_sub)
    if args.ens:
        report["ensemble"] = run_ensemble(args.ens, G, S, weights, args.m_sub, args.max_members)
    if args.mpm:
        report["mpm_tol"] = args.mpm_tol
        report["mpm"] = {}
        l1max = float(G["ax1"][-1]) * 0.98
        eqmax = float(min(G["ax1"][-1], 1.0 / np.sqrt(G["ax3"][0]))) * 0.98
        rng = {"uniaxial": (1.02, l1max), "equibiaxial": (1.02, eqmax), "pure_shear": (1.02, min(l1max, 1.0 / G["ax3"][0] * 0.98))}
        report["mpm_lambda_ranges"] = rng
        for law in laws:
            V = np.column_stack([G["xi"], pb.law_energy(law, G["xi"])])
            report["mpm"][law] = run_mpm(mod, V, law, args.mpm_tol, rng)
        if args.ens and os.path.exists(os.path.join(args.ens, "sample_mean.npz")):
            V, _, _, _ = load_member(os.path.join(args.ens, "sample_mean.npz"))
            report["mpm"]["ensemble_mean"] = run_mpm(mod, V, "ensemble_mean", args.mpm_tol, rng)
    report["wall_s"] = time.time() - t0
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "prop2_verify.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(args.out, "prop2_verify_tables.md"), "w") as f:
        f.write(md_tables(report))
    print(md_tables(report))
    print("wall %.1f s -> %s" % (report["wall_s"], args.out))


if __name__ == "__main__":
    main()
