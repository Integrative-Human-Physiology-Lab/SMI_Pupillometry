"""LID-RIDING SHADING, measured (no lash, no light assumption). log light of sample k at eye point p = texture_s(p) [free per still stretch s] + gain_k + gx_k x + gy_k y + S(u, d; a_k),
u = x - globe centre, d = rows below the lid line at that column, S = S0 + z S1 (z = lid height), separate fields for iris and sclera, bilinear on a grid, smoothness penalty, S -> 0 far below the lid.
prep [dev] -> data/ride_prep*.npz (per sample: pupil outline, lid line, iris polar samples, sclera samples)"""
import ast
from px_lidtrack import *
import scipy.sparse as sp; from scipy.sparse.linalg import lsmr
AN = os.path.join(HERE, "..", "..")
def study_detectors():
    """the two boundary methods of the study, cut out of their own source files (unchanged)"""
    ns = dict(np=np, cv2=cv2, GLINT=200, LOG_OFS=0.)
    for f, names in ((AN + "/iris_inspect_qt.py", ("_bil", "grad_edge_boundary")), (AN + "/batch_all.py", ("contour",))):
        src = open(f, encoding="utf-8").read()
        for n in ast.parse(src).body:
            if isinstance(n, ast.FunctionDef) and n.name in names: exec(ast.get_source_segment(src, n), ns)
    return ns["grad_edge_boundary"], ns["contour"]
GRAD, CONT = study_detectors()
TH = np.radians(np.arange(0, 360, 1.)); TI = np.radians(np.arange(1.5, 360, 3)); OFF = np.arange(12, 100, 6.); SX, SY = np.meshgrid(np.arange(-600, 601, 14.), np.arange(-260, 161, 14.)); SP_ = np.c_[SX.ravel(), SY.ravel()]
def lum(g): return np.maximum((g - 14) / 241, 1e-4) ** (1 / .45)
def to_grey(L): return 14 + 241 * np.maximum(L, 0) ** .45
def polar(pts, c):
    """outline points -> radius at whole degrees (median per degree), nan where none"""
    q = pts - c; t = np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360; r = np.hypot(*q.T); k = t.astype(int) % 360; o = np.full(360, np.nan)
    for j in np.unique(k): o[j] = np.median(r[k == j])
    return o
def glare(u): return cv2.dilate((u > 200).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
def detect(u, c, ab, phi):
    """uint8 picture + start ellipse -> {gradient, intensity}: r(theta) about c at whole degrees, points at glare / weak edges missing"""
    gl = glare(u); out = {}; p, weak = GRAD(u, c[0], c[1], ab[0], ab[1], phi); p = p[~weak]; q, _ = CONT(u, c[0], c[1], (2 * ab[0], 2 * ab[1]), np.degrees(phi)); q = None if q is None else q.reshape(-1, 2).astype(float)
    for n, z in (("gradient", p), ("intensity", q)):
        if z is None or len(z) < 50: out[n] = np.full(360, np.nan); continue
        i = np.clip(z.round().astype(int), 0, [u.shape[1] - 1, u.shape[0] - 1]); out[n] = polar(z[~gl[i[:, 1], i[:, 0]]], np.asarray(c))
    return out
def ellipse(r, c, w=None):
    """robust ellipse of r(theta): centre, mean radius, harmonics"""
    ok = np.isfinite(r) if w is None else np.isfinite(r) & w; q = np.c_[c[0] + r * np.cos(TH + np.pi / 360), c[1] + r * np.sin(TH + np.pi / 360)][ok].astype(np.float32)
    if len(q) < 100: return None
    for _ in range(3):
        (cx, cy), (d1, d2), ang = cv2.fitEllipseDirect(q); a = np.radians(ang); v = (q - [cx, cy]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); e = (np.hypot(v[:, 0] / d1 * 2, v[:, 1] / d2 * 2) - 1) * (d1 + d2) / 4
        if (np.abs(e) < 4).sum() < 90: break
        q = q[np.abs(e) < 4]
    return (cx, cy), (d1 / 2, d2 / 2), a
def nconv(g, m, s): return cv2.GaussianBlur(g * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3), cv2.GaussianBlur(m, (0, 0), s)
def sm(im, x, y, fill=np.nan):
    im = im.astype(np.float32); x, y = x.astype(np.float32).ravel(), y.astype(np.float32).ravel(); return np.concatenate([cv2.remap(im, x[a:a + 30000].reshape(-1, 1), y[a:a + 30000].reshape(-1, 1), cv2.INTER_LINEAR, borderValue=fill).ravel() for a in range(0, len(x), 30000)])
def sample(im, P, lp):
    ps = Pose(*P); u = u8(np.round(im)); pu = pupil(im, ps)[0]
    if pu is None: return None
    c, r = pu; s = detect(u, c, (r, r), 0.)
    if np.isfinite(s["gradient"]).sum() < 150: return None
    e = ellipse(s["gradient"], c)
    if e is None: return None
    (cx, cy), ab, a = e; s = detect(u, (cx, cy), ab, a); y = curve(lp, ps); lid = np.interp(np.arange(W), XS, np.where(np.isfinite(y), y, np.interp(XS, XS[np.isfinite(y)], y[np.isfinite(y)]))); R = np.mean(ab); up = np.arange(-60, 61, 5); gap = float(np.min(cy - R * np.cos(np.radians(up)) - np.interp(cx + R * np.sin(np.radians(up)), np.arange(W), lid)))
    g3 = cv2.GaussianBlur(im, (0, 0), 1.2); bh = cv2.morphologyEx(u8(g3), cv2.MORPH_BLACKHAT, np.ones((1, 19), np.uint8)); th = cv2.morphologyEx(u8(g3), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)); bad = cv2.dilate(((bh > 8) | (th > 18)).astype(np.uint8), np.ones((7, 7), np.uint8)) | glare(u); G_, m = nconv(np.log(lum(im)).astype(np.float32), (~(bad > 0)).astype(np.float32), 3.)
    lc = proj(ps.T + 10.478 * ps.axis + LIM_R * (np.cos(TI)[:, None] * ps.eu + np.sin(TI)[:, None] * ps.ev)); o = proj((ps.T + 10.478 * ps.axis)[None])[0]; el = polar(lc, np.array([cx, cy])); RL = np.interp(np.degrees(TI), np.where(np.isfinite(el))[0], el[np.isfinite(el)], period=360)
    rr = R + OFF[None] * ((RL - R) / 110)[:, None]; ix, iy = cx + rr * np.cos(TI)[:, None], cy + rr * np.sin(TI)[:, None]; sx, sy = o[0] + SP_[:, 0], o[1] + SP_[:, 1]; dist = np.hypot(sx - o[0], sy - o[1]) - np.interp(np.degrees(np.arctan2(sy - o[1], sx - o[0])) % 360, np.degrees(TI), np.hypot(*(lc - o).T)[np.argsort(np.degrees(np.arctan2(*(lc - o).T[::-1])) % 360)], period=360)
    X, Y = np.r_[ix.ravel(), sx], np.r_[iy.ravel(), sy]; v = sm(G_, X, Y); q = sm(m, X, Y, 0); d = Y - np.interp(X, np.arange(W), lid); ok = (q > .5) & (d > 6) & np.isfinite(v) & (Y < H - 10) & (X > 5) & (X < W - 5) & np.r_[np.ones(ix.size, bool), dist > 22]; pin = np.hypot(np.arange(W)[None] - cx, np.arange(H)[:, None] - cy) < R - 25
    return dict(c=(cx, cy), ab=ab, ang=a, R=R, gap=gap, lid=lid[::4].astype(np.float32), rg=s["gradient"], ri=s["intensity"], v=v.astype(np.float32), ok=ok, X=X.astype(np.float32), Y=Y.astype(np.float32), d=d.astype(np.float32), ox=o[0], inner=np.array([np.median(im[pin & (np.arange(H)[:, None] < cy - .4 * R)]), np.median(im[pin & (np.arange(H)[:, None] > cy + .4 * R)])]))
def select(dev=False):
    m = np.load(DAT + "hour_meta.npz"); Q = np.load(DAT + "hour_pose.npz"); L = np.load(DAT + "lidtrack.npz"); g, a = m["g"], L["pose"][:, 0]; ok = (Q["src"] >= 0) & (Q["res"] < 6) & np.isfinite(a) & (m["n_mean"] >= 4); f = ok & (g // 9000 % 2 == 0); A = np.c_[m["phi"], Q["P"][:, 1], np.ones(len(g))]; w = f.copy()
    for _ in range(6): b = np.linalg.lstsq(A[w], a[w], rcond=None)[0]; r = a - A @ b; w = f & (np.abs(r) < 2.5)
    return np.where(ok & (np.abs(r) < 2.5) & (((g >= 48095) & (g <= 50060)) if dev else (g // 9000 % 2 == 0)))[0], m, Q, L, r
def stretches(S, g, P, R, n=8):
    out, cur = [], [0]
    for k in range(1, len(S)):
        rf = np.median(P[cur], 0)
        if g[k] - g[cur[-1]] < 200 and np.abs(P[k, :2] - rf[:2]).max() < 1. and abs(R[k] / np.median(R[cur]) - 1) < .04: cur.append(k)
        else: out.append(cur); cur = [k]
    out.append(cur); return [np.array(c) for c in out if len(c) >= n]
def prep(dev):
    I, m, Q, L, res = select(dev); mm, _ = hour(); rows = []; keep = []; t0 = time.time()
    for n, i in enumerate(I):
        s = sample(grey(mm, i), Q["P"][i], L["pose"][i])
        if s is not None: rows.append(s); keep.append(i)
        if n % 200 == 0: print(n, len(I), "%.0fs" % (time.time() - t0), flush=True)
    K = np.array(keep); np.savez(DAT + ("ride_prep_dev.npz" if dev else "ride_prep.npz"), i=K, g=m["g"][K], a=L["pose"][K, 0], P=Q["P"][K], **{k: np.array([r[k] for r in rows]) for k in rows[0]})
if __name__ == "__main__" and sys.argv[1] == "prep":
    prep(len(sys.argv) > 2)
