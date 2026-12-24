"""TWO_EYES core (repo .venv, CPU): N2 observations, per-frame poses, inverse specular rays, triangulation.

Frames: each unit's own goggle frame as in RIG_REFIT (rrmodel.py): globe centre of the reference eye at the origin, +y up, -z toward
the (virtual) camera, nasal -x. RIGHT unit = the same convention MIRRORED (right-eye pictures flipped), so in both frames nasal is -x.

N2 = the brightest stored component (> 220 grey, >= 5 px; RIG_REFIT collect.py) 20..160 px nasal of the nasal glint, |dy| < 30 px
(the PUZZLES pz01 rule). Its picture position is back-projected through the recording's camera model (m, image roll) onto the
cornea sphere at the frame's pose; the camera ray reflected at that point is the direction to N2's source. A source fixed in the
unit frame makes all these rays meet in one point (parallax from the eye's own motion and from the different seats of the
eye in the goggle across wearings) -> triangulation, no hypothesis about the source needed."""
import os, sys, json, numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import fit as F, rrmodel as M
rig = M.rig
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; OUT = "D:/Komisaruk_Lab/Iris Study/TWO_EYES/"
PAIRS = {"BN_070622": None, "BN_071622": ("BN_071622_L", "BN_071622_R"), "CL_060122": ("CL_060122_L", "CL_060122a_R"),
         "DB_070922": ("DB_070922_L", "DB_070922_R"), "LU_070622": ("LU_070622_L", "LU_070622_R"), "ML_070222": ("ML_070222_L", "ML_070222_R"),
         "NS_071322": ("NS_071322_L", "NS_071322_R"), "WT_051822a": ("WT_051822a_L", "WT_051822a_R"), "WT_051822b": ("WT_051822b_L", "WT_051822b_R")}

def n2_obs(rid):
    """per frame of the recording's pair table (both glints on the cornea or sclera as RIG_REFIT): N2 picture px (centroid of the
    > 220 component; NaN if none), its area, max grey, saturated px; plus the nasal glint's saturated px"""
    P = np.load(RR + "glints/%s_pairs.npz" % rid)["rows"]; C = np.load(RR + "glints/%s.npz" % rid)["comps"]; byg = {}
    for c in C: byg.setdefault(int(c[0]), []).append(c)
    out = np.full((len(P), 5), np.nan)
    for i, r in enumerate(P):
        if not np.isfinite(r[5]): continue
        best = None
        for c in byg.get(int(r[0]), []):
            dx, dy = c[2] - r[7], c[3] - r[8]
            if 20 < dx < 160 and abs(dy) < 30 and (best is None or c[1] > best[1]): best = c
        if best is not None: out[i] = [best[2] - rig.OFF, best[3], best[1], best[4], best[5]]
    return P, out

def ray_dirs(px, m, roll):
    """picture px (n, 2) -> unit camera-ray directions in the goggle frame (inverse of rrmodel.proj with MAG m, ROLL roll)"""
    d = (np.asarray(px, float) - M.PP) / m
    if roll:
        c, s = np.cos(np.radians(-roll)), np.sin(np.radians(-roll)); d = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], -1)
    q = M.PP + d; sx = rig.W - 1 - q[:, 0]; sy = rig.H - q[:, 1]
    v = rig.FW[None] + ((sx - rig.W / 2) / rig.F)[:, None] * rig.RT[None] + ((sy - rig.H / 2) / rig.F)[:, None] * rig.UP[None]
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def frames(rid, rigstate=None, use=(1, 1, 1)):
    """observations + per-frame pose (limbus + both main glints, RIG_REFIT shared LEDs and this recording's m / roll / dz(t)).
    rigstate = (Lt, Ln, pose) to use another rig (profile point); default = parts/<side>_shared.json"""
    side = F.REC[rid][0]
    if rigstate is None:
        S = F.load_part(side + "_shared"); Lt, Ln, pose = np.array(S["LED_temporal"]), np.array(S["LED_nasal"]), S["poses"][rid]
    else: Lt, Ln, pose = rigstate
    A = M.prep(M.load(rid)); Praw, N2 = n2_obs(rid)
    # align: prep() drops rows; match on frame index g
    gi = {int(g): i for i, g in enumerate(Praw[:, 0])}; idx = np.array([gi[int(g)] for g in A["g"]]); N2 = N2[idx]
    d = F.data(rid); A["block"] = (A["t"] // d["block_s"]).astype(int)
    M.MAG, M.ROLL = pose["m"], pose.get("roll", 0.0); M.BR.clear(); M.BR["t"], M.BR["n"] = A["sclT"], A["sclN"]
    try:
        dz = F.dz_frames(rid, A, pose["dz"]); P = M.solve_multi(dz, Lt, Ln, A, use)
        lim, gt, gn = M.model(P, dz, Lt, Ln)
    finally: M.MAG, M.ROLL = 1.0, 0.0; M.BR.clear()
    res = np.c_[np.linalg.norm(lim - A["LIM"], axis=1), np.linalg.norm(gt - A["GT"], axis=1), np.linalg.norm(gn - A["GN"], axis=1)]
    return dict(rid=rid, side=side, A=A, N2=N2, P=P, dz=dz, pose=pose, Lt=Lt, Ln=Ln, res=res, train=(A["block"] % 2 == 0))

def eye_geom(P, dz):
    gz = P[:, :2]; T = np.c_[P[:, 2:4], np.zeros(len(P))] + np.asarray(dz, float).reshape(-1, 1) * M.FW[None]
    ax = rig.rot(gz) @ np.array([0.0, 0.0, -1.0]); cc = T + ax * (-rig.COR_Z); return T, ax, cc

def inverse_rays(fr, sel=None):
    """N2 -> (specular point S, unit direction toward the source r) per frame with an N2 (sel: extra mask)"""
    ok = np.isfinite(fr["N2"][:, 0]) if sel is None else (np.isfinite(fr["N2"][:, 0]) & sel)
    T, ax, cc = eye_geom(fr["P"][ok], fr["dz"][ok]); v = ray_dirs(fr["N2"][ok, :2], fr["pose"]["m"], fr["pose"].get("roll", 0.0))
    o = rig.C0; oc = o - cc; b = (v * oc).sum(1); c = (oc * oc).sum(1) - rig.COR_R ** 2; disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0)); S = o + t[:, None] * v; n = (S - cc) / rig.COR_R
    r = v - 2 * (v * n).sum(1, keepdims=True) * n
    return dict(ok=ok, S=S, r=r, hit=disc > 0, T=T, cc=cc)

def triangulate(S, r, w=None):
    """least-squares point closest to the lines S + t r; returns point, per-ray perpendicular distances, 3x3 normal matrix"""
    w = np.ones(len(S)) if w is None else w; I = np.eye(3); A = np.zeros((3, 3)); b = np.zeros(3)
    for Si, ri, wi in zip(S, r, w):
        Pm = I - np.outer(ri, ri); A += wi * Pm; b += wi * Pm @ Si
    X = np.linalg.solve(A, b); d = X - S; perp = d - (d * r).sum(1, keepdims=True) * r
    return X, np.linalg.norm(perp, axis=1), A

def azel_from(v):
    v = np.asarray(v, float); v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arctan2(-v[..., 0], -v[..., 2])), np.degrees(np.arcsin(v[..., 1]))

def glint_px(fr, L, sel=None):
    """forward model: picture px of the P1 glint of a point source L (unit frame) at each frame's pose (cornea sphere, exact specular)"""
    sel = np.ones(len(fr["P"]), bool) if sel is None else sel
    T, ax, cc = eye_geom(fr["P"][sel], fr["dz"][sel]); Sp, n = M.glint_sphere(cc, rig.COR_R, np.asarray(L, float))
    M.MAG, M.ROLL = fr["pose"]["m"], fr["pose"].get("roll", 0.0)
    try: return M.proj(Sp), Sp, n
    finally: M.MAG, M.ROLL = 1.0, 0.0
