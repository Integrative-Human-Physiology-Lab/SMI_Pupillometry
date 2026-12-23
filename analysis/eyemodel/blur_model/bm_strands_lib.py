"""helpers shared by bm_strands / bm_overlay"""
import json, numpy as np, cv2
from scipy.signal import find_peaks
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector"
OFF, PXMM, TOL = 235, 72.0, 3.0
def load(rid, fold, model):
    z = np.load(f"{OUT}/runs/{rid}_{fold}_{model}_latent.npz", allow_pickle=False); c = np.load(f"{FR}/classified/{rid}.npz", allow_pickle=True)
    A = z["alpha"].astype(np.float32); comp = 1 - np.prod(1 - A, 0)
    return dict(rid=rid, A=A, comp=comp, box=z["lat_box"], depths=z["depths"], border=c["border_steady"].astype(np.float64), xmax=int(c["pupil_full"][0] - OFF - 250))
def to_lat(L, x, y):            # picture px -> 2x latent index (sample i at pic x0 - 0.25 + i/2)
    return (x - L["box"][0] + 0.25) * 2, (y - L["box"][2] + 0.25) * 2
def curve(L, o, step=0.5):
    x = np.arange(10, L["xmax"], step); y = np.interp(x, np.arange(1451), L["border"]) - o; return x, y
def sample(img, L, x, y):
    u, v = to_lat(L, x, y); return cv2.remap(img, u.astype(np.float32)[None], v.astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=0)[0]
def arclen(x, y): return np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
def peaks(p, s):
    p = cv2.GaussianBlur(p.astype(np.float32)[None], (0, 0), 1.0)[0] if len(p) > 3 else p   # 0.5 px samples: sigma 0.5 px
    i, _ = find_peaks(p, height=0.2, prominence=0.12, distance=int(3 / 0.5)); return s[i]
def depth_resolved(L, x, y, s):
    pk = [(float(q), k) for k in range(len(L["A"])) for q in peaks(sample(L["A"][k], L, x, y), s)]; pk.sort(); used = [False] * len(pk); n = 0
    for i, (q, k) in enumerate(pk):
        if used[i]: continue
        used[i] = True; n += 1; grp = {k}
        for j in range(i + 1, len(pk)):
            if pk[j][0] - q > TOL: break
            if not used[j] and (pk[j][1] in grp or any(abs(pk[j][1] - g) == 1 for g in grp)): used[j] = True; grp.add(pk[j][1])
    return n
def det_strands(rid):
    p = f"{FR}/lashid/{rid}.npz"; z = np.load(p, allow_pickle=False); A = z["affine"].astype(np.float64)
    if float(z["ncc"]) < 0.4: return None, A, float(z["ncc"])
    d = json.load(open(f"{DET}/BN_f531_lashes.json")); S = []
    for l in d["lashes"] + d.get("lashes_defocused", []):
        if l.get("detector_cls", l["cls"]) not in ("lash", "lash_defocused") and l not in d.get("lashes_defocused", []): continue
        q = np.array(json.loads(l["points_picture_px"]) if isinstance(l["points_picture_px"], str) else l["points_picture_px"], float); S.append(q @ A[:, :2].T + A[:, 2])
    return S, A, float(z["ncc"])
def det_cross(S, L, o, x, y, s):
    out = []
    for q in S:
        f = q[:, 1] - (np.interp(q[:, 0], np.arange(1451), L["border"]) - o)
        for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            xc = q[i, 0] + (q[i + 1, 0] - q[i, 0]) * f[i] / (f[i] - f[i + 1])
            if x[0] <= xc <= x[-1]: out.append(float(np.interp(xc, x, s)))
    return np.sort(np.array(out))
def f1(a, b):
    if not len(a) or not len(b): return 0.0
    m = 0; used = set()
    for q in a:
        j = np.argmin(np.abs(b - q))
        if abs(b[j] - q) <= TOL and j not in used: used.add(j); m += 1
    return 2 * m / (len(a) + len(b))
