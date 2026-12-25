"""lash_triang common: frames, lid poses, projection, the measured border (BN_070622 LEFT). CPU only, numpy.

Coordinates (same as montecarlo v1 / mc_geom, which this re-uses read-only):
  the eye frame of geom_bn at L Scratch f531 (raw 48686): globe centre = origin, +y up, -z toward the camera, nasal = -x;
  picture px = full px - 235 (1451 x 1080, mirrored as the real frames: image-right = nasal for this LEFT eye).
  Every lash point lives in the f531 LID FRAME. A frame (view) moves the lid by its pose (montecarlo v1 mc_render.transform):
     P1 = Rz(roll) Ry(yaw) Rx(a_r) P + (dx, dy, dz)       rigid lid pose relative to f531 (rotation about the globe centre + slide)
     P2 = Rx(c0 + c1 u + c2 u^2) P1, u = (full column - cx) / 400      the along-lid BEND (angle profile), per exposure sub-step
  and projects it with the fixed camera C = C_REF - eyeT (geom_bn; the eye translation of that frame).
Lid poses = montecarlo v1 views (LASH_MATCH/montecarlo/views/*.npz: rig, prof, sw, eyeT, cx; mc_pose / mc_closedpose).
Frames (read-only caches, all decoded SEQUENTIALLY from RAW by their owners = decoded-frame index g):
  C1 / C2 / C3 windows (LASH_MATCH/closure/windows/*.npy, picture area, consecutive g), fullrec reopening windows
  (fullrec/windows/<id>.npy, g = window[0] + t), montecarlo_v2/frames/g<g>.png (f531 and neighbours).
Cleaning = the closure agent's cl8 / mc2_data clean (fixed-pattern offset of the part removed, hot / dead pixels filled)."""
import os, sys, json, glob, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, cv2
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_TRIANG/"; REV = OUT + "REVIEW/"
REPO = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/"
sys.path.insert(0, LM + "depth/code")
import geom_bn as G
OFF, W, H = 235, 1451, 1080; PART0_N = 49380
F_PX = float(G.F)
CAL = {0: REPO + "_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz",
       1: REPO + "_cache/calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz"}
INPUTS = {}                                     # path -> md5 of every input file read (logged by each step)

def md5(path, log=True):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    d = h.hexdigest()
    if log: INPUTS[path] = d
    return d

def md5_quick(path):
    """large caches (GB windows): md5 of size + first / last 16 MB (full md5 of a 1.2 GB window takes ~10 s; logged as such)"""
    h = hashlib.md5(); n = os.path.getsize(path); h.update(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 24)); f.seek(max(0, n - (1 << 24))); h.update(f.read(1 << 24))
    INPUTS[path] = "quick:" + h.hexdigest(); return INPUTS[path]

_cal = {}
def calib(part):
    if part not in _cal:
        md5(CAL[part]); c = np.load(CAL[part]); fpn = c["pix_mean_dev"].astype(np.float32)[:, OFF:OFF + W]; bad = np.zeros((H, W), np.uint8)
        for y, x in np.r_[c["hot"], c["dead"]]:
            if OFF <= x < OFF + W: bad[y, x - OFF] = 1
        _cal[part] = (fpn, cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0)
    return _cal[part]

def clean(im, g):
    fpn, bad = calib(0 if g < PART0_N else 1); x = im.astype(np.float32) - fpn
    m = cv2.medianBlur(np.clip(x, 0, 255).astype(np.uint8), 5).astype(np.float32); x[bad] = m[bad]; return np.clip(x, 0, 255)

# ------------------------------------------------------------------------------------------------ frames
_win = {}
def _window(path, fpath=None, first=None):
    if path not in _win:
        md5_quick(path); A = np.load(path, mmap_mode="r")
        g0 = int(np.load(fpath)[0]) if fpath else int(first)
        if fpath: md5(fpath)
        _win[path] = (A, g0)
    return _win[path]

def _fullrec_first():
    md5(LM + "fullrec/reopenings.json"); d = json.load(open(LM + "fullrec/reopenings.json"))
    return {r["id"]: int(r["window"][0]) for r in (d if isinstance(d, list) else d["reopenings"])}
_FRF = None

def raw_frame(g):
    """picture-area grey uint8 of decoded frame g from whichever cache holds it (no video decoding here)"""
    global _FRF
    for nm in ("C1", "C2", "C3"):
        A, g0 = _window(LM + f"closure/windows/{nm}.npy", LM + f"closure/windows/{nm}_frames.npy")
        if g0 <= g < g0 + len(A): return np.array(A[g - g0])
    p = LM + f"montecarlo_v2/frames/g{g}.png"
    if os.path.exists(p): md5(p); return cv2.imread(p, 0)
    if _FRF is None: _FRF = _fullrec_first()
    for rid, g0 in _FRF.items():
        if g0 <= g < g0 + 19:
            A, _ = _window(LM + f"fullrec/windows/{rid}.npy", first=g0); return np.array(A[g - g0])
    raise FileNotFoundError(f"g{g} in no cache")

def frame(g): return clean(raw_frame(g), g)

# ------------------------------------------------------------------------------------------------ lid poses (v1 views)
VIEWS = LM + "montecarlo/views/"
def load_view(name):
    p = VIEWS + name + ".npz"; md5(p); z = np.load(p, allow_pickle=True)
    rig = np.r_[np.asarray(z["rig"], float), np.zeros(6 - len(z["rig"]))]
    return dict(name=name, g=int(z["g"]), kind=str(z["kind"]), rig=rig, prof=np.asarray(z["prof"], float).reshape(-1, 3),
                sw=np.asarray(z["sw"], float), eyeT=np.asarray(z["eyeT"], float), cx=float(z["cx"]), speed=float(z["speed"]),
                pose_src=str(z["pose_src"]) if "pose_src" in z else "")
def all_view_names(): return sorted(os.path.basename(f)[:-4] for f in glob.glob(VIEWS + "*.npz"))

def rot_x(P, deg):
    a = np.radians(deg); y, z = P[..., 1], P[..., 2]; u, v = -z, y
    u2, v2 = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a); return np.stack([np.broadcast_to(P[..., 0], v2.shape), v2, -u2], -1)
def rot_y(P, deg):
    a = np.radians(deg); x, z = P[..., 0], P[..., 2]; return np.stack([x * np.cos(a) + z * np.sin(a), P[..., 1], -x * np.sin(a) + z * np.cos(a)], -1)
def rot_z(P, deg):
    a = np.radians(deg); x, y = P[..., 0], P[..., 1]; return np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), P[..., 2]], -1)

def cam_proj(P, eyeT):
    C = G.C_REF - np.asarray(eyeT, float); v = P - C; z = v @ G.Fw; sx = W / 2 + F_PX * (v @ G.Rt) / z; sy = H / 2 + F_PX * (v @ G.Up) / z
    return np.stack([W - 1 - sx, H - sy], -1), z

def to_view(P, v, rig=None, prof=None, step=None):
    """lid-frame points (..., 3) -> eye-frame points of view v for each exposure sub-step: (S, ..., 3)"""
    rig = v["rig"] if rig is None else rig; prof = v["prof"] if prof is None else prof
    P1 = rot_z(rot_y(rot_x(np.asarray(P, float), rig[0]), rig[4]), rig[5]) + rig[1:4]
    q, _ = cam_proj(P1, v["eyeT"]); u = (q[..., 0] + OFF - v["cx"]) / 400.0
    return np.stack([rot_x(P1, p[0] + p[1] * u + p[2] * u * u) for p in prof], 0)

def project(P, v, rig=None, prof=None):
    """lid-frame points -> picture px (..., 2) (exposure-weighted mean over sub-steps) and axial depth"""
    X = to_view(P, v, rig, prof); q, z = cam_proj(X, v["eyeT"]); w = v["sw"] / v["sw"].sum()
    return np.tensordot(w, q, (0, 0)), np.tensordot(w, z, (0, 0))

# ------------------------------------------------------------------------------------------------ lid margin + root curve (f531 lid frame)
def margin_curve():
    """the f531 lid border (fullrec f531_border.npy, checked) lifted onto the globe = the posterior lid MARGIN in the lid frame, and the
    ROOT curve (margin + THICK 1.36 mm along the globe normal: the lash line at the skin; mc_geom.RootLine's definition)"""
    p = LM + "fullrec/f531_border.npy"; md5(p); md5(LM + "fullrec/motionlash_model.npz")
    G.set_eye_translation(np.load(LM + "fullrec/motionlash_model.npz")["ref_eyeT"].astype(np.float64))
    b = np.load(p).astype(float); X = np.arange(W, dtype=float); Pb, nb = G.globe_hit(X, b); ok = np.all(np.isfinite(Pb), 1)
    G.set_eye_translation(np.zeros(3))
    return X[ok], Pb[ok], Pb[ok] + G.THICK * nb[ok]

# ------------------------------------------------------------------------------------------------ measured border (independent of the pose)
def measure_border(im, ypred, half=60, step=2, maxdy=4, lam=0.6, inner=3, outer=14):
    """the lid BORDER as seen: per column, bright lid margin above -> dark band / eye below. score(y) = mean(I[y-outer..y-inner]) -
    mean(I[y+inner..y+outer]) on the frame smoothed sigma 1.5 px across (the border blur is ~3.6 px) and 4 px along x (lashes are
    oblique); searched only within +-half px of a prediction (wide: 60 px); best continuous path by dynamic programming (|dy| <= maxdy
    per step-px column). Glint / sparkle pixels (white top-hat > 18 or > 230) are set to the local median first.
    Returns xs, y (nan where the edge is weak: score < 3 grey), score."""
    g = np.clip(im, 0, 255).astype(np.uint8)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sp = cv2.dilate(((th > 18) | (g > 230)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f = im.astype(np.float32).copy(); f[sp] = cv2.medianBlur(g, 11)[sp]
    sm = cv2.GaussianBlur(f, (0, 0), sigmaX=4, sigmaY=1.5); c = np.vstack([np.zeros((1, W), np.float32), np.cumsum(sm, 0)])
    xs = np.arange(4, W - 4, step); yp = np.interp(xs, np.arange(len(ypred)), ypred); ok = np.isfinite(yp)
    dys = np.arange(-half, half + 1); S = np.full((len(xs), len(dys)), -50.0, np.float32)
    for i, (x, y0) in enumerate(zip(xs, yp)):
        if not np.isfinite(y0): continue
        ys = np.round(y0 + dys).astype(int); v = (ys - outer >= 0) & (ys + outer < H)
        yv = ys[v]; A = (c[yv - inner + 1, x] - c[yv - outer, x]) / (outer - inner + 1); B = (c[yv + outer + 1, x] - c[yv + inner, x]) / (outer - inner + 1)
        S[i, v] = A - B
    acc = S[0].copy(); bp = np.zeros(S.shape, int); n = len(dys)
    for i in range(1, len(xs)):
        best = np.full(n, -1e9); arg = np.zeros(n, int)
        for dd in range(-maxdy, maxdy + 1):
            sh = np.roll(acc, dd) - lam * abs(dd)
            if dd > 0: sh[:dd] = -1e9
            elif dd < 0: sh[dd:] = -1e9
            m = sh > best; best[m] = sh[m]; arg[m] = (np.arange(n) - dd)[m]
        acc = best + S[i]; bp[i] = arg
    path = np.zeros(len(xs), int); path[-1] = int(np.argmax(acc))
    for i in range(len(xs) - 1, 0, -1): path[i - 1] = bp[i, path[i]]
    sc = S[np.arange(len(xs)), path]; y = yp + dys[path]
    scs = np.convolve(sc, np.ones(9) / 9, "same"); y = np.where((scs >= 3) & ok, y, np.nan)
    return xs, y, sc

def to_u8(im): return np.clip(im, 0, 255).astype(np.uint8)
def put(img, lines, y0=22, dy=22, scale=0.55, col=(255, 255, 255)):
    for k, t in enumerate(lines): cv2.putText(img, t, (8, y0 + dy * k), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
def header(width, lines, h=None, scale=0.55):
    h = h or (14 + 22 * len(lines)); a = np.zeros((h, width, 3), np.uint8); put(a, lines, scale=scale); return a
def log_inputs(path):
    json.dump(INPUTS, open(path, "w"), indent=1)
