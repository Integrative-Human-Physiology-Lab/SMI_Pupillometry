"""Shared-rig model for the all-subject LED refit (repo .venv, CPU). Geometry = LASH_MATCH/light_model rig.py (imported read-only,
which imports geom_bn read-only): camera = geom_bn current aim (fitted on BN_070622 LEFT), cornea sphere r 7.89 mm, centre 5.96 mm
in front of the globe centre, exact specular glint, limbus centre 10.48 mm in front of the globe centre.

Goggle frame = BN_070622 LEFT eye frame at the L Scratch reference (anatomical: nasal -x, +y up, -z to the camera). RIGHT eyes are
handled in the MIRRORED anatomical frame (image flipped, same camera model) with their own LED pair.

Per frame: gaze (2) + T x/y (2), solved from the limbus centre + ONE glint (4 eq., 4 unknowns); the OTHER glint is predicted
(cross-prediction = the criterion and the test; a glint never enters its own pose). Per recording: dz = eye shift along the camera
axis (mm, + = away from the camera), i.e. the per-person/per-wearing depth (px/mm). BN_070622 LEFT has dz = 0 by definition."""
import sys, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/light_model")
import rig
from sessions import OUT
FW = rig.FW / np.linalg.norm(rig.FW)
LEDS_OLD = (rig.LEDS_OLD["LED_temporal"].copy(), rig.LEDS_OLD["LED_nasal"].copy())
def load(rid):
    """glint pairs from pairs.py (FULL-frame px, right flipped)"""
    z = np.load(OUT + "glints/%s_pairs.npz" % rid); R = z["rows"]
    return dict(rid=rid, side=str(z["side"]), subj=str(z["subject"]), fps=float(z["fps"]), rows=R)
def prep(d, mode="union"):
    """arrays of a recording: limbus/glints in picture px, block, limbus R. mode "union": each glint < 0.97 R (cornea) or > 1.05 R (sclera)
    from the limbus centre (the limbus band is excluded); "cornea": both < 0.97 R"""
    R = d["rows"]; ok = np.all(np.isfinite(R[:, 5:9]), 1); good = lambda r: (r < 0.97) | (r > 1.05) if mode == "union" else (r < 0.97)
    ok &= good(R[:, 11]) & good(R[:, 12])
    R = R[ok]
    return dict(g=R[:, 0].astype(int), t=R[:, 1], LIM=np.c_[R[:, 2] - rig.OFF, R[:, 3]], LR=R[:, 4], GT=np.c_[R[:, 5] - rig.OFF, R[:, 6]],
                GN=np.c_[R[:, 7] - rig.OFF, R[:, 8]], block=(R[:, 1] // 300).astype(int), sclT=R[:, 11] > 1.0, sclN=R[:, 12] > 1.0)
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP   # SHARED_PARAMS.json (2026-12-24)
SCL_R = SP.value("eye.sclera_R_mm"); CAP_COR = np.sqrt(1 - (SP.value("eye.limbus_R_mm") / rig.COR_R) ** 2); CAP_SCL = rig.D_LIM / SCL_R   # cos of the limbus angle seen from each centre
def glint_sphere(c, r, L, it=12):
    """specular point on a sphere (centre c (n, 3), radius r) for LED L seen from the camera (exact, fixed-point)"""
    u = rig.C0 - c; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = L - c; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    for _ in range(it):
        S = c + r * n; u = rig.C0 - S; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = L - S; v /= np.linalg.norm(v, axis=-1, keepdims=True)
        n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return c + r * n, n
UNION = True
def glint_union(gz, T, L, scl=None):
    """glint on the cornea cap if the corneal specular point lies on the cap, else on the sclera sphere (r 12 about the globe
    centre). UNION False -> the full corneal sphere (BN refit model)"""
    ax = rig.rot(gz) @ np.array([0.0, 0.0, -1.0]); cc = T + ax * (-rig.COR_Z); Sc, nc = glint_sphere(cc, rig.COR_R, L)
    if not UNION: return Sc
    Ss, ns = glint_sphere(np.asarray(T, float), SCL_R, L)
    if scl is None: on_cap = (nc * ax).sum(-1) > CAP_COR
    else: on_cap = ~scl     # branch FORCED by where the glint is observed (inside the limbus -> cornea, outside -> sclera)
    return np.where(on_cap[:, None], Sc, Ss)
MAG = 1.0   # per-session magnification (px/mm scale about the principal point; SMI focus = sensor movement, DE20001763U1). Set per recording by the caller.
PP = np.array([rig.W - 1 - rig.W / 2, rig.H / 2])
ROLL = 0.0  # per-session image rotation (deg, about the principal point): a lens/sensor twisted while focusing. Set per recording by the caller.
def proj(P):
    d = rig.proj(P) - PP
    if ROLL:
        c, s = np.cos(np.radians(ROLL)), np.sin(np.radians(ROLL)); d = np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1)
    return PP + MAG * d
def model(P, dz, Lt, Ln):
    """dz: scalar or per-frame array (time-varying eye depth)"""
    gz = P[:, :2]; T = np.c_[P[:, 2:4], np.zeros(len(P))] + np.asarray(dz, float).reshape(-1, 1) * FW[None]
    return proj(rig.axis_point(gz, T, rig.D_LIM)), proj(glint_union(gz, T, Lt, BR.get("t"))), proj(glint_union(gz, T, Ln, BR.get("n")))
BR = {}   # per-call forced branches (set by cross() from the data: D["sclT"], D["sclN"])
def solve_pose(dz, Lt, Ln, D, use, P0=None, it=20, fix_gaze=None):
    """vectorised per-frame LM; use = (limbus, temporal, nasal) observations"""
    n = len(D["LIM"]); P = np.zeros((n, 4)) if P0 is None else P0.copy(); free = [0, 1, 2, 3]
    if fix_gaze is not None: P[:, :2] = fix_gaze; free = [2, 3]
    lam = np.full(n, 1e-3)
    def res(P):
        l, a, b = model(P, dz, Lt, Ln); r = []
        if use[0]: r.append(l - D["LIM"])
        if use[1]: r.append(a - D["GT"])
        if use[2]: r.append(b - D["GN"])
        return np.concatenate(r, 1)
    r0 = res(P); h = np.array([1e-3, 1e-3, 1e-4, 1e-4])
    for _ in range(it):
        J = np.zeros(r0.shape + (len(free),))
        for j, k in enumerate(free):
            Pk = P.copy(); Pk[:, k] += h[k]; J[..., j] = (res(Pk) - r0) / h[k]
        A = np.einsum("nri,nrj->nij", J, J) + lam[:, None, None] * np.eye(len(free))[None]; b = -np.einsum("nri,nr->ni", J, r0)
        st = np.linalg.solve(A, b[..., None])[..., 0]; Pn = P.copy(); Pn[:, free] += st; rn = res(Pn)
        better = (rn ** 2).sum(1) < (r0 ** 2).sum(1); P[better] = Pn[better]; r0[better] = rn[better]; lam = np.where(better, lam * 0.3, lam * 10)
    return P
GRID = [(gx, gy) for gx in (-20, -10, 0, 10, 20) for gy in (-10, 0, 10)]
def used_res(P, dz, Lt, Ln, D, use):
    l, a, b = model(P, dz, Lt, Ln); r = [l - D["LIM"]] + ([a - D["GT"]] if use[1] else []) + ([b - D["GN"]] if use[2] else []); return (np.concatenate(r, 1) ** 2).sum(1)
def solve_multi(dz, Lt, Ln, D, use, it=20):
    """cold start: LM from a gaze grid; per frame keep the start with the smallest residual of the USED observations (never the
    predicted glint); ties (|diff| < 0.01 px^2) -> smallest |gaze|"""
    best, bc = None, None
    for g0 in GRID:
        P0 = np.zeros((len(D["LIM"]), 4)); P0[:, :2] = g0; P = solve_pose(dz, Lt, Ln, D, use, P0, it=it); c = used_res(P, dz, Lt, Ln, D, use) + 1e-4 * (P[:, :2] ** 2).sum(1)
        if best is None: best, bc = P, c
        else: m = c < bc; best[m] = P[m]; bc[m] = c[m]
    return best
def cross(dz, Lt, Ln, D, cache=None, key=None, it=20):
    """nasal predicted from limbus + temporal, temporal from limbus + nasal. Returns err_n, err_t (n, 2), Pa, Pb.
    Without a cached pose: multi-start (solve_multi); with one: warm start."""
    c = cache if cache is not None else {}
    BR.clear()
    if "sclT" in D: BR["t"], BR["n"] = D["sclT"], D["sclN"]
    try: return _cross(dz, Lt, Ln, D, c, cache, key, it)
    finally: BR.clear()
def _cross(dz, Lt, Ln, D, c, cache, key, it):
    Pa = solve_pose(dz, Lt, Ln, D, (1, 1, 0), c[(key, "a")], it=it) if (key, "a") in c else solve_multi(dz, Lt, Ln, D, (1, 1, 0))
    Pb = solve_pose(dz, Lt, Ln, D, (1, 0, 1), c[(key, "b")], it=it) if (key, "b") in c else solve_multi(dz, Lt, Ln, D, (1, 0, 1))
    if cache is not None: cache[(key, "a")], cache[(key, "b")] = Pa, Pb
    return model(Pa, dz, Lt, Ln)[2] - D["GN"], model(Pb, dz, Lt, Ln)[1] - D["GT"], Pa, Pb
def dirv(a, e):
    a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
def from_azel(a, e, r): return r * dirv(a, e)
q = lambda v: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2), n=int(len(v))) if len(v) else dict(median=None, p90=None, n=0)
def soft(c, F_S=3.0): return np.sign(c) * F_S * np.sqrt(2 * (np.sqrt(1 + (c / F_S) ** 2) - 1))
def dz_from_limbus(LR_med, LR_ref, dist_ref=float(np.linalg.norm(rig.C0) - rig.D_LIM)):
    """depth from the limbus size alone (equal anatomical limbus radius assumed): distance camera -> limbus plane scales as 1 / radius in px"""
    return dist_ref * (LR_ref / LR_med - 1.0)
