"""Baker-Ericksen (BE) inequalities of the reduced energy in log-stretch
coordinates, and the discrete objects of Proposition 2 (vertex-averaged
gradients on the production mesh). Pure numpy; no repository import.

Coordinates: xi = (x1, x2) = (ln l1, ln l3), e2 = ln l2 = -x1 - x2.
Gradient:    G = (G1, G3) = (dW/dx1, dW/dx2) of the reduced energy
             = (sigma1 - sigma2, sigma3 - sigma2)   [eq. (fw:sigmadiff)].

BE (weak form, all pairs):  (sigma_i - sigma_j)(e_i - e_j) >= 0, i.e.
    s_a * G1          >= 0,  s_a = sgn(e1 - e2) = sgn(2 x1 + x2)
    s_b * G3          >= 0,  s_b = sgn(e3 - e2) = sgn(x1 + 2 x2)
    s_c * (G1 - G3)   >= 0,  s_c = sgn(e1 - e3) = sgn(x1 - x2)
For fixed signs these are linear homogeneous in G; the admissible set K(xi)
is a closed convex cone that depends on xi only through s(xi). On each of
the six open sectors (one per strict ordering of the stretches) s has no
zero entry and K = C_pi, the sector cone; on the six rays where two
stretches coincide one entry of s is 0 and K is larger; at xi = 0, K = R^2.
"""
from __future__ import annotations

import numpy as np

LINE_NAMES = ("l1=l2", "l3=l2", "l1=l3")      # zero sets of the three line forms
PAIR_NAMES = ("s1-s2", "s3-s2", "s1-s3")
# unit normals of the three lines in (x1, x2), for distances
_LINE_NORMALS = np.array([[2.0, 1.0], [1.0, 2.0], [1.0, -1.0]])
_LINE_NORMALS = _LINE_NORMALS / np.linalg.norm(_LINE_NORMALS, axis=1, keepdims=True)


def line_forms(xi):
    """(..., 3): (e1 - e2, e3 - e2, e1 - e3) = (2x1 + x2, x1 + 2x2, x1 - x2)."""
    xi = np.asarray(xi, dtype=np.float64)
    x1, x2 = xi[..., 0], xi[..., 1]
    return np.stack([2.0 * x1 + x2, x1 + 2.0 * x2, x1 - x2], axis=-1)


def sign_pattern(xi, tol=1e-12):
    """(..., 3) int signs of line_forms, 0 where |form| <= tol (on the line)."""
    L = line_forms(xi)
    s = np.sign(L)
    s[np.abs(L) <= tol] = 0.0
    return s.astype(np.int64)


def line_distance(xi):
    """Euclidean distance (in xi) to the nearest of the three lines."""
    xi = np.asarray(xi, dtype=np.float64)
    return np.min(np.abs(xi @ _LINE_NORMALS.T), axis=-1)


def nearest_line(xi):
    """Index (0, 1, 2) of the nearest line (LINE_NAMES)."""
    xi = np.asarray(xi, dtype=np.float64)
    return np.argmin(np.abs(xi @ _LINE_NORMALS.T), axis=-1)


def be_forms(G):
    """(..., 3) stress differences (sigma1-sigma2, sigma3-sigma2, sigma1-sigma3)."""
    G = np.asarray(G, dtype=np.float64)
    return np.stack([G[..., 0], G[..., 1], G[..., 0] - G[..., 1]], axis=-1)


def be_violation(G, s):
    """max(0, -min_j s_j * form_j(G)): 0 iff G in K(s) (the BE cone)."""
    r = np.asarray(s, dtype=np.float64) * be_forms(G)
    return np.maximum(0.0, -np.min(r, axis=-1))


def ordering_of(s):
    """Name of the ordering for a sign pattern (e.g. 'l1>l2>l3'); '' if s has a
    zero entry, 'inconsistent' for the two impossible strict patterns."""
    s = tuple(int(v) for v in s)
    if 0 in s:
        return ""
    sa, sb, sc = s   # sgn(e1-e2), sgn(e3-e2), sgn(e1-e3)
    # rank each index by the number of others it exceeds
    gt = {(1, 2): sa > 0, (2, 1): sa < 0, (3, 2): sb > 0, (2, 3): sb < 0, (1, 3): sc > 0, (3, 1): sc < 0}
    wins = {i: sum(1 for j in (1, 2, 3) if j != i and gt[(i, j)]) for i in (1, 2, 3)}
    if sorted(wins.values()) != [0, 1, 2]:
        return "inconsistent"
    order = sorted((1, 2, 3), key=lambda i: -wins[i])
    return ">".join("l%d" % i for i in order)


def sector_cone_description(s):
    """Human-readable cone of a strict sign pattern, in (G1, G3)."""
    sa, sb, sc = (int(v) for v in s)
    parts = ["G1 %s 0" % (">=" if sa > 0 else "<="),
             "G3 %s 0" % (">=" if sb > 0 else "<="),
             "G1 - G3 %s 0" % (">=" if sc > 0 else "<=")]
    return ", ".join(parts)


def third_implied(s):
    """True when the (1,3) inequality follows from the other two (quadrant cone:
    l2 is the middle stretch)."""
    sa, sb, sc = (int(v) for v in s)
    # G1 sa >= 0 and G3 sb >= 0 imply sc (G1 - G3) >= 0 iff sa = sc and sb = -sc
    return sa == sc and sb == -sc


def strict_patterns():
    """The six consistent strict sign patterns, one per ordering."""
    out = []
    for sa in (1, -1):
        for sb in (1, -1):
            for sc in (1, -1):
                if ordering_of((sa, sb, sc)) not in ("", "inconsistent"):
                    out.append((sa, sb, sc))
    return out


# ---------------------------------------------------------------------------
# mesh objects
# ---------------------------------------------------------------------------

def face_gradients(P, S, w):
    """Constant gradient a_f of the P1 interpolant on each triangle (eq.
    mesh:facegrad), in the coordinates of P. Returns (a (nf, 2), area (nf,))."""
    a, b, c = (P[S[:, i]] for i in range(3))
    det = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    gx = np.stack([b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]], axis=1) / det[:, None]
    gy = np.stack([c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]], axis=1) / det[:, None]
    wf = w[S]
    grad = np.column_stack([(gx * wf).sum(axis=1), (gy * wf).sum(axis=1)])
    return grad, 0.5 * np.abs(det)


def vertex_gradients(S, a_f, area, n_vertices, weights="area"):
    """Recovered vertex gradients: 'area' = area-weighted mean over the star
    (eq. mesh:vertgrad); 'count' = unweighted mean (the implementation:
    ConstitutiveMeshModel._precompute_gradients, mesh_stress_operator)."""
    if weights == "area":
        wt = area
    elif weights == "count":
        wt = np.ones_like(area)
    else:
        raise ValueError(weights)
    num = np.zeros((n_vertices, 2))
    den = np.zeros(n_vertices)
    for i in range(3):
        np.add.at(num, S[:, i], wt[:, None] * a_f)
        np.add.at(den, S[:, i], wt)
    return num / np.maximum(den, 1e-300)[:, None]


def face_sign_pattern(sv, S):
    """(sf (nf, 3), straddle (nf, 3) bool) from the vertex patterns sv: sf is the
    common non-zero sign per line (0 where the face straddles that line)."""
    V = sv[S]                                  # (nf, 3 vertices, 3 lines)
    pos = (V > 0).any(axis=1)
    neg = (V < 0).any(axis=1)
    straddle = pos & neg
    sf = np.where(pos, 1, np.where(neg, -1, 0))
    sf[straddle] = 0
    return sf.astype(np.int64), straddle


def barycentric_lattice(m):
    """(n, 3) barycentric coordinates (i, j, k)/m with i + j + k = m."""
    pts = [(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]
    return np.array(pts, dtype=np.float64) / m


def star_faces(S, n_vertices):
    """CSR-style incidence: (indptr, face ids) of the faces around each vertex."""
    v = S.ravel()
    f = np.repeat(np.arange(len(S)), 3)
    order = np.argsort(v, kind="stable")
    counts = np.bincount(v, minlength=n_vertices)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    return indptr, f[order]


# ---------------------------------------------------------------------------
# exact laws (unit initial shear modulus), 3-argument form
# ---------------------------------------------------------------------------
# Ogden (1972) three-term fit to Treloar: mu_p in MPa, alpha_p.
OGDEN72_MU = (0.618, 0.00118, -0.00981)
OGDEN72_ALPHA = (1.3, 5.0, -2.0)
MR_C1, MR_C2 = 0.4, 0.1          # W = c1 (I1 - 3) + c2 (I2 - 3), mu = 2 (c1 + c2) = 1


def _stretches(x):
    l1, l3 = np.exp(x[..., 0]), np.exp(x[..., 1])
    return l1, 1.0 / (l1 * l3), l3


def law_energy(name, x):
    """Reduced energy W(ln l1, ln l3) / mu of an exact law."""
    l1, l2, l3 = _stretches(x)
    if name == "neo_hookean":
        return 0.5 * (l1 ** 2 + l2 ** 2 + l3 ** 2 - 3.0)
    if name == "mooney_rivlin":
        return (MR_C1 * (l1 ** 2 + l2 ** 2 + l3 ** 2 - 3.0)
                + MR_C2 * (l1 ** -2 + l2 ** -2 + l3 ** -2 - 3.0))
    if name == "ogden1972":
        mu0 = 0.5 * sum(m * a for m, a in zip(OGDEN72_MU, OGDEN72_ALPHA))
        W = 0.0
        for m, a in zip(OGDEN72_MU, OGDEN72_ALPHA):
            W = W + m / a * (l1 ** a + l2 ** a + l3 ** a - 3.0)
        return W / mu0
    raise ValueError(name)


def law_gradient(name, x):
    """Exact (G1, G3) = (tau1 - tau2, tau3 - tau2), tau_i = l_i dW/dl_i."""
    l1, l2, l3 = _stretches(x)
    if name == "neo_hookean":
        tau = [l ** 2 for l in (l1, l2, l3)]
    elif name == "mooney_rivlin":
        tau = [2.0 * MR_C1 * l ** 2 - 2.0 * MR_C2 * l ** -2 for l in (l1, l2, l3)]
    elif name == "ogden1972":
        mu0 = 0.5 * sum(m * a for m, a in zip(OGDEN72_MU, OGDEN72_ALPHA))
        tau = [sum(m * l ** a for m, a in zip(OGDEN72_MU, OGDEN72_ALPHA)) / mu0 for l in (l1, l2, l3)]
    else:
        raise ValueError(name)
    return np.stack([tau[0] - tau[1], tau[2] - tau[1]], axis=-1)


LAWS = ("neo_hookean", "mooney_rivlin", "ogden1972")


# ---------------------------------------------------------------------------
# rays (two stretches equal) and point location
# ---------------------------------------------------------------------------
# direction of each ray in (x1, x2) = (ln l1, ln l3); t > 0 along it
RAYS = {
    "uniaxial_tension (l1>l2=l3)": (np.array([2.0, -1.0]), 1),       # on l3=l2 line, l1 largest
    "equibiaxial_tension (l1=l2>l3)": (np.array([1.0, -2.0]), 0),    # on l1=l2 line
    "l1=l3>l2": (np.array([1.0, 1.0]), 2),
    "l2>l1=l3": (np.array([-1.0, -1.0]), 2),
    "l3>l1=l2": (np.array([-1.0, 2.0]), 0),
    "l2=l3>l1": (np.array([-2.0, 1.0]), 1),
}


def locate(P, S, X, eps=1e-12):
    """Brute-force point location: (face index or -1, barycentric (n, 3))."""
    X = np.atleast_2d(X)
    a, b, c = P[S[:, 0]], P[S[:, 1]], P[S[:, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = np.minimum(np.minimum(a, b), c) - 1e-12
    hi = np.maximum(np.maximum(a, b), c) + 1e-12
    fid = -np.ones(len(X), dtype=np.int64)
    bary = np.zeros((len(X), 3))
    best = np.full(len(X), -np.inf)
    for i, x in enumerate(X):
        cand = np.flatnonzero(np.all((x >= lo) & (x <= hi), axis=1))
        if cand.size == 0:
            continue
        aa, bb, cc, dd = a[cand], b[cand], c[cand], det[cand]
        b1 = ((bb[:, 0] - x[0]) * (cc[:, 1] - x[1]) - (bb[:, 1] - x[1]) * (cc[:, 0] - x[0])) / dd
        b2 = ((cc[:, 0] - x[0]) * (aa[:, 1] - x[1]) - (cc[:, 1] - x[1]) * (aa[:, 0] - x[0])) / dd
        b3 = 1.0 - b1 - b2
        m = np.minimum(np.minimum(b1, b2), b3)
        j = int(np.argmax(m))
        if m[j] >= -eps:
            fid[i] = cand[j]
            bary[i] = (b1[j], b2[j], b3[j])
            best[i] = m[j]
    return fid, bary


def ray_check(P, S, abar, n_per_ray=400, rel_tol=1e-12, sign_tol=1e-12):
    """g on the six rays against the enlarged cone K(ray); Prop. (c): if the
    three vertices of the containing triangle lie in the closure of the two
    sectors adjacent to the ray (not on another ray, not at the origin) and
    their vertex gradients satisfy BE at their own positions, g must satisfy
    BE at the ray point."""
    sv = sign_pattern(P, sign_tol)
    rV = be_violation(abar, sv) / np.maximum(np.linalg.norm(abar, axis=1), 1e-300)
    out = {}
    r_max = np.max(np.linalg.norm(P, axis=1))
    for name, (d, j0) in RAYS.items():
        t = np.linspace(0.0, r_max, n_per_ray + 1)[1:]
        X = t[:, None] * d[None, :] / np.linalg.norm(d)
        fid, bary = locate(P, S, X)
        ok = fid >= 0
        if not ok.any():
            out[name] = {"n_points_in_hull": 0}
            continue
        Xf, fidf, by = X[ok], fid[ok], bary[ok]
        g = np.einsum("ni,nid->nd", by, abar[S[fidf]])
        sX = sign_pattern(Xf, sign_tol)
        v = be_violation(g, sX) / np.maximum(np.linalg.norm(g, axis=1), 1e-300)
        # hypothesis of (c)
        Vs = sv[S[fidf]]                           # (n, 3 vertices, 3 lines)
        others = [k for k in range(3) if k != j0]
        same_side_other = np.all(Vs[:, :, others] == sX[:, None, others], axis=(1, 2))
        vert_ok = np.all(rV[S[fidf]] <= rel_tol, axis=1)
        hyp = same_side_other & vert_ok
        out[name] = {"n_points_in_hull": int(ok.sum()),
                     "t_range_in_hull": [float(t[ok].min()), float(t[ok].max())],
                     "viol_rel>1e-12": int((v > 1e-12).sum()), "viol_rel>1e-3": int((v > 1e-3).sum()),
                     "hyp_c_points": int(hyp.sum()),
                     "viol_on_hyp_c (Prop. (c): must be 0)": int((hyp & (v > rel_tol)).sum()),
                     "max_rel": float(v.max())}
    return out


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------

def analyse_mesh(P, S, w, weights="area", m_sub=6, rel_tols=(1e-12, 1e-3), exact=None,
                 sign_tol=1e-12):
    """All BE checks of Proposition 2 on one mesh.

    P (nv, 2) vertices in (ln l1, ln l3); S (nf, 3) triangles; w (nv,) energies;
    weights: vertex-gradient weights ('area' | 'count'); exact: None or a callable
    xi -> exact gradient (for the O(h) band bound).
    A violation is counted when viol / max(|G|, floor) > rel_tol, with
    floor = 1e-9 * median |vertex gradient| (rel_tols[0] = round-off level).
    """
    nv = len(P)
    a_f, area = face_gradients(P, S, w)
    abar = vertex_gradients(S, a_f, area, nv, weights)
    sv = sign_pattern(P, sign_tol)
    sf, straddle = face_sign_pattern(sv, S)
    straddling = straddle.any(axis=1)
    edges = [P[S[:, (i + 1) % 3]] - P[S[:, i]] for i in range(3)]
    h_f = np.max(np.stack([np.linalg.norm(e, axis=1) for e in edges], axis=1), axis=1)
    scale_floor = 1e-9 * float(np.median(np.linalg.norm(abar, axis=1)))

    def rel(viol, G):
        return viol / np.maximum(np.linalg.norm(G, axis=-1), scale_floor)

    tol0 = rel_tols[0]
    out = {"n_vertices": int(nv), "n_faces": int(len(S)), "weights": weights,
           "sign_tol": sign_tol, "m_sub": m_sub, "rel_tols": list(rel_tols)}

    # --- geometry: sectors, vertices on lines, straddling faces
    on_line = (sv == 0)
    out["vertices_on_line"] = {LINE_NAMES[j]: int(on_line[:, j].sum()) for j in range(3)}
    out["vertex_at_origin"] = int(np.all(on_line, axis=1).sum())
    out["faces_straddling"] = {LINE_NAMES[j]: int(straddle[:, j].sum()) for j in range(3)}
    out["faces_straddling_any"] = int(straddling.sum())
    sectors = {}
    for f_s in strict_patterns():
        name = ordering_of(f_s)
        in_s = (~straddling) & np.all(sf == np.array(f_s), axis=1)
        sectors[name] = {"cone": sector_cone_description(f_s), "quadrant": third_implied(f_s),
                         "n_faces_in_closed_sector": int(in_s.sum()),
                         "n_vertices_open_sector": int(np.all(sv == np.array(f_s), axis=1).sum())}
    out["sectors"] = sectors

    # --- sample points (barycentric lattice incl. vertices / edges / interior)
    B = barycentric_lattice(m_sub)                               # (q, 3)
    Vf = P[S]                                                    # (nf, 3, 2)
    X = np.einsum("qi,fid->fqd", B, Vf)                          # (nf, q, 2)
    sX = sign_pattern(X, sign_tol)                               # (nf, q, 3)
    g = np.einsum("qi,fid->fqd", B, abar[S])                     # interpolated g
    dist_h = line_distance(X) / h_f[:, None]

    # (F) face-constant gradients a_f against K(xi) at every sample point of T_f
    vF = be_violation(a_f[:, None, :], sX)                      # (nf, q)
    rF = rel(vF, np.broadcast_to(a_f[:, None, :], vF.shape + (2,)))
    face_ok = np.all(rF <= tol0, axis=1)
    out["face_gradient"] = {}
    for t in rel_tols:
        bad = np.any(rF > t, axis=1)
        out["face_gradient"]["rel>%g" % t] = {
            "faces_in_one_closed_sector": int((bad & ~straddling).sum()),
            "faces_straddling": int((bad & straddling).sum()),
        }
    out["face_gradient"]["n_faces_in_one_closed_sector"] = int((~straddling).sum())
    out["face_gradient"]["n_faces_straddling"] = int(straddling.sum())
    out["face_gradient"]["max_rel_in_sector"] = float(rF[~straddling].max()) if (~straddling).any() else 0.0
    per_sector_face = {}
    for f_s in strict_patterns():
        sel = (~straddling) & np.all(sf == np.array(f_s), axis=1)
        per_sector_face[ordering_of(f_s)] = {"n": int(sel.sum()),
                                             "bad(rel>%g)" % tol0: int(np.any(rF[sel] > tol0, axis=1).sum()),
                                             "bad(rel>%g)" % rel_tols[-1]: int(np.any(rF[sel] > rel_tols[-1], axis=1).sum())}
    out["face_gradient"]["per_sector"] = per_sector_face

    # (Va) vertex gradients at their own point: abar_k in K(xi_k)
    vV = be_violation(abar, sv)
    rV = rel(vV, abar)
    indptr, fids = star_faces(S, nv)
    star_regular = np.ones(nv, dtype=bool)      # every incident face in one closed sector and a_f OK
    star_single_sector = np.ones(nv, dtype=bool)
    for k in range(nv):
        fs = fids[indptr[k]:indptr[k + 1]]
        star_regular[k] = (not straddling[fs].any()) and face_ok[fs].all()
        star_single_sector[k] = (not straddling[fs].any()) and (len({tuple(r) for r in sf[fs]}) == 1)
    out["vertex_gradient"] = {"n_star_regular": int(star_regular.sum()),
                              "n_star_single_sector": int(star_single_sector.sum()),
                              "on_line_and_star_regular": int((on_line.any(axis=1) & star_regular).sum())}
    # local mesh size at a vertex: largest diameter of its incident faces
    h_v = np.zeros(nv)
    np.maximum.at(h_v, S.ravel(), np.repeat(h_f, 3))
    dv_h = line_distance(P) / np.maximum(h_v, 1e-300)
    for t in rel_tols:
        bad = rV > t
        e = {
            "all": int(bad.sum()),
            "star_regular (Prop. (a): must be 0)": int((bad & star_regular).sum()),
            "star_not_regular": int((bad & ~star_regular).sum()),
            "on_a_line": int((bad & on_line.any(axis=1)).sum()),
            "ordered_sector": int((bad & (sv[:, 0] >= 0) & (sv[:, 1] <= 0)).sum()),
        }
        if bad.any():
            e["dist_to_line_over_h_max"] = float(dv_h[bad].max())
            near = nearest_line(P[bad])
            e["nearest_line"] = {LINE_NAMES[j]: int((near == j).sum()) for j in range(3)}
        out["vertex_gradient"]["rel>%g" % t] = e

    # (Vb) hypothesis of Prop. (b): T_f in one closed sector, its vertex gradients in C_{sf}
    vb = be_violation(abar[S], sf[:, None, :])                   # (nf, 3)
    rb = rel(vb, abar[S])
    hyp = (~straddling) & np.all(rb <= tol0, axis=1)
    out["hypothesis_b"] = {"n_faces": int(hyp.sum()), "n_faces_not": int((~hyp).sum()),
                           "n_faces_single_sector_but_vertex_outside_cone": int(((~straddling) & ~hyp).sum())}

    # (G) interpolated g against K(xi) at all sample points
    vG = be_violation(g, sX)
    rG = rel(vG, g)
    out["interpolated_g"] = {"n_points": int(rG.size)}
    for t in rel_tols:
        bad = rG > t
        badf = np.any(bad, axis=1)
        entry = {"points": int(bad.sum()), "faces": int(badf.sum()),
                 "faces_hyp (Prop. (b): must be 0)": int((badf & hyp).sum()),
                 "faces_band": int((badf & ~hyp).sum()),
                 "faces_band_straddling": int((badf & straddling).sum())}
        # points in the closed ordered sector l1 >= l2 >= l3 (the solver's query sector)
        ordered = (sX[..., 0] >= 0) & (sX[..., 1] <= 0)
        entry["points_ordered_sector"] = int((bad & ordered).sum())
        entry["faces_ordered_sector"] = int(np.any(bad & ordered, axis=1).sum())
        entry["faces_hyp_ordered_sector"] = int((np.any(bad & ordered, axis=1) & hyp).sum())
        bo = bad & ordered
        if bo.any():
            entry["ordered_dist_to_line_over_h_max"] = float(dist_h[bo].max())
            near_o = nearest_line(X[bo])
            entry["ordered_nearest_line"] = {LINE_NAMES[j]: int((near_o == j).sum()) for j in range(3)}
            entry["ordered_max_rel"] = float(rG[bo].max())
        if bad.any():
            dh = dist_h[bad]
            entry["dist_to_line_over_h"] = {"median": float(np.median(dh)), "p90": float(np.percentile(dh, 90)),
                                            "max": float(dh.max())}
            entry["dist_bins_over_h"] = {"[0,1)": int((dh < 1).sum()), "[1,2)": int(((dh >= 1) & (dh < 2)).sum()),
                                         "[2,3)": int(((dh >= 2) & (dh < 3)).sum()), ">=3": int((dh >= 3).sum())}
            near = nearest_line(X[bad])
            entry["nearest_line"] = {LINE_NAMES[j]: int((near == j).sum()) for j in range(3)}
            entry["max_rel"] = float(rG[bad].max())
        out["interpolated_g"]["rel>%g" % t] = entry
    out["band_faces_dist_to_line_over_h_max"] = float(
        (line_distance(Vf.mean(axis=1))[~hyp] / h_f[~hyp]).max()) if (~hyp).any() else 0.0
    out["h_max"] = float(h_f.max())
    out["h_min"] = float(h_f.min())

    out["rays"] = ray_check(P, S, abar)

    # exact laws: BE of the exact gradient and the band bound viol(g) <= sqrt(2) |g - grad W|
    if exact is not None:
        Gx = exact(X)
        vx = be_violation(Gx, sX)
        out["exact"] = {"max_rel_violation_exact_gradient": float(rel(vx, Gx).max())}
        err = np.linalg.norm(g - Gx, axis=-1)
        ratio = np.where(vG > 0, vG / np.maximum(np.sqrt(2.0) * err, 1e-300), 0.0)
        out["exact"]["max_violation_over_sqrt2_err"] = float(ratio.max())
        relerr = err / np.maximum(np.linalg.norm(Gx, axis=-1), scale_floor)
        out["exact"]["rel_err_g_percentiles_50_90_99"] = [float(v) for v in np.percentile(relerr, [50, 90, 99])]
    return out, {"a_f": a_f, "abar": abar, "sv": sv, "sf": sf, "straddle": straddle, "hyp": hyp,
                 "star_regular": star_regular, "rV": rV, "rF": rF, "rG": rG}
