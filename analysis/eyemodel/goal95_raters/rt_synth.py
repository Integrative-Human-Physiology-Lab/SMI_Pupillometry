"""Synthetic eye clips with KNOWN truth for the rater test: a small 3D scene (globe, moving upper lid, lashes rooted on the lids, two lights).
A lash is a hair in front of everything; a shadow is that hair projected from a light onto the globe with its penumbra; a surface line is painted
on the globe or on the skin. No study data, no model output and no fitted parameter enter. mm, orthographic camera on -z, 57 px/mm."""
import numpy as np, cv2
np.seterr(over='ignore')
from rt_common import *
S0 = 57.0; CX, CY = 725, 520; RG = 12.0; SIG = np.array([1.2, 1.6, 2.2, 3.0, 4.2, 6.0, 8.5, 12.0]); YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); X0, Y0 = (XX - CX) / S0, (CY - YY) / S0
def px(P): return np.c_[P[:, 0] * S0 + CX, CY - P[:, 1] * S0]
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def noise(rng, s, amp): g = cv2.GaussianBlur(rng.standard_normal((H // 2, W // 2)).astype(np.float32), (0, 0), s / 2); return cv2.resize(g / g.std() * amp, (W, H))
def splat(curves, scale=1.0):
    """optical depth image of curves [(px polyline, width px, sigma px, tau)]: thin blurred lines"""
    D = np.zeros((H, W), np.float32); B = {}
    for P, w, s, tau in curves:
        ok = np.isfinite(P).all(1) & np.isfinite(s); st = np.r_[np.linalg.norm(np.diff(np.nan_to_num(P, nan=1e6), axis=0), axis=1), 0]; ok &= st < 12; k = np.abs(np.log(np.maximum(s, .5))[:, None] - np.log(SIG)[None]).argmin(1)
        for j in np.unique(k[ok]): m = ok & (k == j); B.setdefault(j, []).append(np.c_[P[m], (w * tau * st)[m]])
    for j, L in B.items():                                    # wide blurs at quarter resolution
        z = 4 if SIG[j] > 4 else 1; h, w = H // z, W // z + 1; q = np.vstack(L); x, y = (q[:, 0] + .5) / z - .5, (q[:, 1] + .5) / z - .5; i0, j0 = np.floor(x).astype(int), np.floor(y).astype(int); g = np.zeros(h * w)
        for a in (0, 1):
            for b in (0, 1):
                xi, yi = i0 + a, j0 + b; m = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h); g += np.bincount(yi[m] * w + xi[m], (q[:, 2] * np.abs(1 - a - (x - i0)) * np.abs(1 - b - (y - j0)))[m], h * w)
        g = cv2.GaussianBlur(g.reshape(h, w).astype(np.float32), (0, 0), float(SIG[j]) / z); D += g[:, :W] if z == 1 else cv2.warpAffine(g, np.array([[z, 0, (z - 1) / 2], [0, z, (z - 1) / 2]]), (W, H), flags=1) / z**2
    return D
class Scene:
    def __init__(s, seed):
        r = s.rng = np.random.default_rng(seed); s.kv = r.uniform(.016, .026); s.kl = r.uniform(.010, .018); s.low = r.uniform(-5.4, -4.6)
        s.led = np.array([[r.uniform(12, 24), r.uniform(1, 10), r.uniform(-32, -24)], [-r.uniform(12, 24), r.uniform(1, 10), r.uniform(-32, -24)]]); s.pw = r.dirichlet([4, 4]); s.src = r.uniform(.8, 2.0)
        s.lash = [s.hair(True) for _ in range(r.integers(45, 80))] + [s.hair(False) for _ in range(r.integers(18, 34))]
        s.pup = r.uniform(1.6, 3.0); s.lim = 5.85; s.gr = dict(iris=r.uniform(62, 85), scl=r.uniform(85, 115), skin=r.uniform(88, 120)); s.tn = [noise(r, 3, 1.0), noise(r, 14, 1.0), noise(r, 40, 1.0)]
        s.surf = []                                           # (kind, 3D or lid-frame points, width px, sigma, tau)
        for _ in range(r.integers(7, 12)):                    # vessels on the sclera
            sd = r.choice([-1, 1]); p = np.array([sd * r.uniform(6.3, 9.5), r.uniform(-3.5, 3.5)]); a = np.pi * (sd > 0) + r.normal(0, .8); q = [p]; k = r.normal(0, .02)
            for _ in range(70): a += k + r.normal(0, .05); p = p + .05 * np.array([np.cos(a), np.sin(a)]); q.append(p)
            s.surf.append(("globe", s.on(np.array(q)), r.uniform(2, 4.5), r.uniform(1.4, 2.8), r.uniform(.12, .4)))
        for _ in range(r.integers(6, 11)):                    # iris furrows: arcs and radial streaks
            t0 = r.uniform(0, 2 * np.pi)
            if r.random() < .5: t = np.linspace(t0, t0 + r.uniform(.3, .8), 60); rr = r.uniform(s.pup + .6, 5.3) + .1 * np.sin(3 * t)
            else: rr = np.linspace(s.pup + .3, r.uniform(4.4, 5.5), 60); t = t0 + r.normal(0, .1) * (rr - 3)
            s.surf.append(("globe", s.on(np.c_[rr * np.cos(t), rr * np.sin(t)]), r.uniform(2, 5), r.uniform(1.4, 2.8), r.uniform(.12, .35)))
        for _ in range(r.integers(4, 8)):                     # skin creases: fixed to the upper lid or to the lower lid
            up = r.random() < .6; x = np.linspace(0, r.uniform(1.5, 4), 60) + r.uniform(-9, 6); h = (r.uniform(1.8, 5) if up else r.uniform(-3, -1.2)) + r.normal(0, .25) * (x - x[0]) + r.normal(0, .06) * (x - x[0])**2
            s.surf.append(("up" if up else "lo", np.c_[x, h], r.uniform(2, 5), r.uniform(1.4, 3), r.uniform(.12, .35)))
        n = r.integers(120, 260); s.spk = np.c_[r.uniform(-11, 11, n), .7 + r.exponential(.9, n), r.uniform(.8, 2.2, n), r.uniform(40, 260, n)]
    def on(s, q): return np.c_[q, -np.sqrt(np.maximum(RG**2 - (q**2).sum(1), 1))]
    def hair(s, up):
        """hair in the lid frame: root abscissa + 3D offsets; upper hairs start forward / slightly down and curl up, lower hairs the opposite"""
        r = s.rng; L = r.uniform(5, 9.5) if up else r.uniform(2.5, 5.5); n = 120; u = np.linspace(0, 1, n); a = np.radians(r.normal(-28 if up else 5, 12) + (r.uniform(35, 115) if up else -r.uniform(20, 80)) * u**1.1); x = r.uniform(-11, 11); sp = np.radians(3.2 * x + r.normal(0, 13) + r.normal(0, 14) * u)
        d = np.c_[np.sin(sp) * np.cos(a * .6), np.sin(a), -np.cos(a) * np.cos(sp)]; P = np.cumsum(d, 0) * L / n; return dict(up=up, x=x, h=r.uniform(.5, 1.3), P=P, w=r.uniform(3.2, 5) * np.clip(1.05 - u, .12, 1)**.6, tau=r.uniform(.5, 1.3))
    def upper(s, x, top): return top - s.kv * x**2
    def lower(s, x): return s.low + s.kl * x**2
    def frame(s, top, gaze):
        """top: height of the upper lid margin (mm). -> clean image and every curve in px, with what it is"""
        x = X0[0]; ym = np.maximum(s.upper(x, top), s.lower(x)); lo = s.lower(x); R = ry(gaze[0]) @ rx(gaze[1]); n = s.tn
        zz = -np.sqrt(np.maximum(RG**2 - X0**2 - Y0**2, 1)); e = np.stack([X0, Y0, zz], -1) @ R; rr = np.hypot(e[..., 0], e[..., 1]); st = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1)
        I = s.gr["iris"] + 3 * n[0] + 5 * n[1] - 22 * np.exp(-((rr - 5.6) / .45)**2); I = I + (s.gr["scl"] + 5 * n[2] - I) * st(5.7, 6.2, rr); I = 12 + (I - 12) * st(s.pup - .04, s.pup + .04, rr)
        C = []; g3 = lambda P: P @ R.T
        for k, (kind, P, w, sg, tau) in enumerate(s.surf):
            q = px(g3(P)) if kind == "globe" else px(np.c_[P[:, 0], (s.upper(P[:, 0], top) if kind == "up" else s.lower(P[:, 0])) + P[:, 1]]); C.append(dict(cls="surface", id=f"s{k}", kind=kind, P=q, w=np.full(len(q), w), s=np.full(len(q), sg), tau=tau))
        for k, h in enumerate(s.lash):
            y = (max(s.upper(h["x"], top), s.lower(h["x"])) + h["h"]) if h["up"] else s.lower(h["x"]) - h["h"] * .7; phi = np.arcsin(np.clip(y / 14, -1, 1)); root = np.array([h["x"], y, -np.sqrt(max((RG + 1)**2 - h["x"]**2 - y**2, 9))])
            P3 = h["P"] @ rx(phi).T + root if h["up"] else h["P"] + root          # the hair turns with the lid
            blur = 1.4 + .16 * np.abs(P3[:, 2] + 13.5) * 1.0; C.append(dict(cls="lash", id=f"l{k}", kind="up" if h["up"] else "lo", P=px(P3), w=h["w"], s=np.hypot(blur, h["w"] / 3.46), tau=h["tau"]))
            for j, L in enumerate(s.led):
                d = P3 - L; b = (d * L).sum(1); a = (d * d).sum(1); q = b * b - a * ((L @ L) - RG**2); t = np.where(q > 0, (-b - np.sqrt(np.maximum(q, 0))) / a, np.nan); Q = L + t[:, None] * d; hgt = np.linalg.norm(Q - P3, axis=1); sg = s.src * .3 * hgt / np.linalg.norm(P3 - L, axis=1) * S0
                yq = np.interp(np.nan_to_num(Q[:, 0]), x, ym); yl = np.interp(np.nan_to_num(Q[:, 0]), x, lo); Q[(t < 1) | (Q[:, 1] > yq - .1) | (Q[:, 1] < yl + .05)] = np.nan
                if np.isfinite(Q[:, 0]).sum() > 15: C.append(dict(cls="shadow", id=f"l{k}L{j}", kind="cast", P=px(Q), w=h["w"], s=np.hypot(1.5, sg), tau=h["tau"], led=j))
        up = 1 / (1 + np.exp(-(Y0 - ym[None]) * 25)); low = 1 / (1 + np.exp((Y0 - lo[None]) * 25)); f = lambda c: (c["P"], c["w"], c["s"], c["tau"]); 
        def compose(skip=None):
            K = [c for c in C if c["id"] != skip]; J = I * np.exp(-splat([f(c) for c in K if c["cls"] == "surface" and c["kind"] == "globe"]))
            for j in (0, 1): J = J * (1 - s.pw[j] * (1 - np.exp(-splat([f(c) for c in K if c["cls"] == "shadow" and c["led"] == j]))))
            J = J * (1 - .35 * np.exp(-np.maximum(ym[None] - Y0, 0) / .45)); sk = (s.gr["skin"] + 2.5 * n[1] + 6 * n[2] + 1.5 * n[0]) * (1 - .25 * np.exp(-((Y0 - ym[None]) / .25)**2)); sk = sk * np.exp(-splat([f(c) for c in K if c["cls"] == "surface" and c["kind"] != "globe"]))
            J = J + (sk - J) * np.maximum(up, low); q = s.spk; ys = np.maximum(s.upper(q[:, 0], top), s.lower(q[:, 0])) + q[:, 1]; 
            sp = np.zeros((H, W), np.float32)
            for a, b, c, e_ in zip(q[:, 0], ys, q[:, 2], q[:, 3]):
                xi, yi = int(a * S0 + CX), int(CY - b * S0)
                if 6 < xi < W - 6 and 6 < yi < H - 6: sp[yi, xi] += e_ * c * c * 6
            J = J + cv2.GaussianBlur(sp, (0, 0), 1.7); D = splat([f(c) for c in K if c["cls"] == "lash"]); T = np.exp(-D); J = J * T + 26 * (1 - T)
            for L in s.led: gx, gy = L[0] * .16, L[1] * .16; vis = gy < np.interp(gx, x, ym) and gy > np.interp(gx, x, lo); J = J + (400 * np.exp(-(((X0 - gx)**2 + (Y0 - gy)**2) / .02)) if vis else 0)
            return J
        J = compose(); return J, C, compose, dict(margin=px(np.c_[x[::10], ym[::10]]), lower=px(np.c_[x[::10], lo[::10]]))
def camera(J, rng):
    """sensor noise + block-coding loss, like the recorder"""
    v = np.clip(J + rng.normal(0, 2.6, J.shape), 0, 255).astype(np.uint8); return cv2.imdecode(cv2.imencode(".jpg", v, [1, 62])[1], 0)
def clip(seed, n=13):
    """a clip of n frames with the lid moving; returns scene, frames, per-frame curves, compose() and edges of the anchor frame"""
    s = Scene(seed); r = s.rng; a = int(r.integers(4, n - 4)); state = int(r.integers(0, 3)); y1 = [r.uniform(3.6, 5.0), r.uniform(.5, 3.2), r.uniform(-4.8, -1.5)][state]; amp = r.uniform(.6, 2.2) * r.choice([-1, 1]); g0 = r.normal(0, .06, 2); g1 = r.normal(0, .02, 2); t = (np.arange(n) - a) / n; top = np.clip(y1 + amp * np.sin(t * r.uniform(2, 4)), -5.2, 5.6); F, C = [], []
    for i in range(n):
        J, c, comp, edge = s.frame(top[i], g0 + g1 * np.sin(5 * t[i])); F.append(camera(J, r)); C.append(c)
        if i == a: anchor = (J, comp, edge)
    return dict(F=F, a=a, state=["open", "partly lowered", "closed"][state], C=C, pw=s.pw, J=anchor[0], compose=anchor[1], edge=anchor[2])
