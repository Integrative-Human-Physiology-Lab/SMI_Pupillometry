"""Known-truth items planted INTO real clips (PREREG section 9 g): lash, shadow of a real lash, surface line, nothing, near.
 lash     shape of a real lash (training blocks), turned to the local lash direction, beside a real lash at a measured spacing; depth and width drawn
          from measured lashes; replaces the pixels (I T + L (1 - T)); rides on the measured motion of the lid
 shadow   a REAL lash of the frame is the caster: height 0.4 -> 1.4-3.2 mm above the surface, light off axis (elevation 5-55 deg, either side: the
          physics job leaves the weak compact source's place open), projected onto the lid skin among the lashes or onto the globe in every frame; soft (measured streak
          width and depth) with a broad faint halo (dome); MULTIPLIED into the real pixels, on its own side of the lid margin only, not on highlights
 surface  a crease on the lid skin (moves with the skin) or a vessel / iris line on the eye (moves with the eye), multiplied in
 nothing  a lash-shaped line in the same places where the untouched frame has no darker line; near = 8-12 px beside a planted lash"""
import pickle, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rt_common import *
import rt_items as I, rt_round1 as R1, rt_frames as FR, rt_synth as SY
WORK = ROOT + "_work/"; S0, RG, GX, GY = 57.0, 12.0, 566.0, 520.0; YY = np.arange(H, dtype=np.float32)[:, None]; LANE = (-24, -16, -9, -4, 0, 4, 9, 16, 24)
D = None; SANITY = R1.sanity_cols()
def near_sanity(P): return any(((P[:, 0] > a) & (P[:, 0] < b) & (P[:, 1] > c) & (P[:, 1] < d)).mean() > .3 for a, b, c, d in SANITY)   # same rule as round 1
def arc(P):
    """the longest piece of a traced line that is one smooth arc (a hair bends one way; a trace that hopped between hairs does not)"""
    P = resample(P, 2.0)
    for n, i in ((n, i) for n in (75, 55, 40, 30) for i in range(0, len(P) - n, 10)):
        p = P[i:i + n]; t = np.linspace(-1, 1, n); Q = np.c_[np.polyval(np.polyfit(t, p[:, 0], 2), t), np.polyval(np.polyfit(t, p[:, 1], 2), t)]; a = np.unwrap(np.arctan2(*tang(Q).T[::-1]))
        if np.linalg.norm(Q - p, axis=1).max() < 2 and abs(a[-1] - a[0]) < 1.9: return resample(Q, 1.0)
    return None
def data():
    global D
    if D is None:
        D = pickle.load(open(WORK + "plant.pkl", "rb")); S = D["S"]; hair = []; D["bg"] = [b for b in D["bg"] if not banned(b[0])]
        for P in S["shapes"]:
            Q = arc(P)
            if Q is not None: hair.append(Q)
        S["shapes"] = hair; S["streak"] = [q for q in S["streak"] if q[0] < 2.2 * q[3] and q[1] < 13]; S["lash"] = [q for q in S["lash"] if q[0] < 3.5 * q[3]]
    return D
def thirds(im, P, off=9): return [line_contrast(im, h, off) for h in np.array_split(resample(P, 1.5), 3)]
def step(im, P, off):
    """brightness step across the line in the untouched frame: a line planted on an edge would read as the edge"""
    P = resample(P, 2.0); T = tang(P); N = np.c_[-T[:, 1], T[:, 0]]; g = cv2.blur(im, (5, 5)); v = lambda Q: g[Q[:, 1].astype(int).clip(0, H - 1), Q[:, 0].astype(int).clip(0, W - 1)].astype(float); return abs(float(np.median(v(P + off * N) - v(P - off * N))))
def surf(x, y, r=RG): return -np.sqrt(np.maximum(r * r - x * x - y * y, 4.0))
def cast(P, h, L, r=RG):
    """shadow of points P (px) at height h (mm) above the surface, light L (mm, +x right, +y up, -z toward the camera) -> px"""
    x, y = (P[:, 0] - GX) / S0, (GY - P[:, 1]) / S0; Q = np.c_[x, y, surf(x, y, r) - h]; d = unit(Q - L); b = (d * L).sum(1); q = b * b - (L @ L - r**2); t = -b - np.sqrt(np.where(q > 0, q, np.nan)); X = L + t[:, None] * d; return np.c_[X[:, 0] * S0 + GX, GY - X[:, 1] * S0]
def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
def eye_motion(F, a, y):
    """translation of the eye per frame: median optical flow of features on the eye below the lid, away from highlights"""
    m = ((YY > y[None] + 35) & (YY < 900)).astype(np.uint8); m[:, :150] = 0; m[:, -200:] = 0; m[cv2.dilate(F[a], np.ones((25, 25), np.uint8)) > 200] = 0; q = cv2.goodFeaturesToTrack(F[a], 150, .01, 12, mask=m); out = {a: np.zeros(2)}
    if q is None or len(q) < 15: return out
    for sg in (1, -1):
        c, i, s = q.copy(), a, np.zeros(2)
        while 0 <= i + sg < len(F):
            n, st, _ = cv2.calcOpticalFlowPyrLK(F[i], F[i + sg], c, None, winSize=(21, 21), maxLevel=2); k = st[:, 0] > 0
            if k.sum() < 12: break
            d = np.median((n - c)[k, 0], 0); s = s + d; c = n[k]; i += sg; out[i] = s.copy()
    return out
def rand_line(rng, L, wig):
    a = np.cumsum(rng.normal(0, wig, int(L / 4)) + rng.normal(0, .012)); a = np.cumsum(a) * .15; p = np.cumsum(np.c_[np.cos(a), np.sin(a)] * 4, 0); return p - p.mean(0)
def turn(P, to, rng, jit):
    d = P[-1] - P[0]; return move(P, rot=np.degrees(to - np.arctan2(d[1], d[0])) + rng.normal(0, jit))
def items_of(args):
    """tries `want` = [(cls, kind)] on one background clip; at most `cap` items"""
    g, state, want, seed, cap = args; Z = data(); rng = np.random.default_rng(seed); F = [Z["V"][g + d] for d in range(-FR.HALF, FR.HALF + 1)]; a = FR.HALF; im = F[a]; y = Z["M"][g]; S = Z["S"]; out = []
    dom = np.array([[70, 60], [W - 70, 60], [W - 70, H - 60], [70, H - 60]], float); L = R1.ridges(im, dom); dy = lambda P: float(np.median(P[:, 1] - y[np.clip(P[:, 0].astype(int), 0, W - 1)])); lo, hi = ((-190, 10) if state != "closed" else (-20, 260)); fr = [P for P in L if lo < dy(P) < hi]
    c = np.array([P.mean(0) for P in fr]) if fr else np.zeros((0, 2)); dense = [i for i in range(len(fr)) if (np.linalg.norm(c - c[i], axis=1) < 75).sum() >= 3]
    if len(dense) < 2: return out
    eye = None; ST = np.array([s[:2] for s in S["streak"]]); LS = np.array([s[:3] for s in S["lash"]]); sp = LS[np.isfinite(LS[:, 2]), 2]
    for cls, kind in want:
        for _ in range(400 if cls == "shadow" else 60):
            C = fr[dense[rng.integers(len(dense))]]; t = tang(smooth(C)); m = len(C) // 2; ori = np.arctan2(t[m, 1], t[m, 0]); nv = np.array([-t[m, 1], t[m, 0]]) * rng.choice([-1, 1]); dep, sg = LS[rng.integers(len(LS)), :2]; mult, soft = False, 9; hgt = None; host = C
            if cls in ("lash", "near", "nothing"):
                B = S["shapes"][rng.integers(len(S["shapes"]))] * rng.uniform(.8, 1.2) * [rng.choice([-1, 1]), 1]; off = float(np.clip(rng.choice(sp), 8, 45)); jit = 12 if cls != "nothing" or kind == "along" else 45; P = turn(B, ori, rng, jit); P = resample(P - P.mean(0) + C[m] + nv * off, 1.0)
            elif cls == "surface":
                Lg = rng.uniform(60, 150); mult = True
                if kind == "crease": P = rand_line(rng, Lg, .02); x0 = C[m] + nv * rng.uniform(5, 45); sl = np.arctan(np.gradient(y)[int(np.clip(x0[0], 0, W - 1))]); P = resample(turn(P, sl, rng, 18) + x0, 1.0)
                else:
                    x0 = np.array([rng.uniform(120, W - 160), 0]); x0[1] = y[int(x0[0])] + rng.uniform(35, 220); P = resample(move(rand_line(rng, Lg, .06), *x0, rot=rng.uniform(0, 180)), 1.0)
            else:
                mult = True; C = arc(C)
                if C is None: continue
                dep, sg = ST[rng.integers(len(ST))]; soft = max(9, 2.4 * sg); u = np.linspace(0, 1, len(C)); root = np.abs(C[[0, -1], 1] - y[np.clip(C[[0, -1], 0].astype(int), 0, W - 1)]).argmin(); u = u if root == 0 else 1 - u; hgt = .4 + rng.uniform(1, 2.8) * u; el, az = np.radians(rng.uniform(5, 55)), np.radians(rng.uniform(15, 60) * rng.choice([-1, 1])); src = 38 * np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)]); skin = state == "closed" or rng.random() < .75; rad = RG + 1.5 * skin; P = cast(C, hgt, src, rad)      # falls on the lid skin (1.5 mm in front of the globe) or on the eye
                k = np.isfinite(P).all(1) & np.r_[True, np.linalg.norm(np.diff(np.nan_to_num(P, nan=1e6), axis=0), axis=1) < 4]; dl = np.nan_to_num(P[:, 1]) - y[np.clip(np.nan_to_num(P[:, 0]).astype(int), 0, W - 1)]; k &= (dl > 10) if not skin else (dl > -900) if state == "closed" else (dl < -6)
                e = np.flatnonzero(np.diff(np.r_[0, k, 0])); i0, i1 = max(zip(e[::2], e[1::2]), key=lambda q: q[1] - q[0], default=(0, 0))
                if i1 - i0 < 38: continue
                vis = P[i0:i1]; v = np.unwrap(np.arctan2(*tang(vis).T[::-1]))
                if abs(v.max() - v.min()) > 1.9: continue                                  # folded projection
            w0 = vis if cls == "shadow" else P
            if w0.min() < 3 or w0[:, 0].max() > W - 4 or w0[:, 1].max() > H - 4: continue
            q = window(w0, rng.uniform(38, 110), rng)
            if length(q) < 38: continue
            mark = smooth(q)
            if cls == "near": n_ = tang(mark).mean(0); mark_ = move(mark, *(np.array([-n_[1], n_[0]]) * rng.choice([-1, 1]) * rng.uniform(8, 12)))
            if not I.inside(mark) or R1.glare(im, mark) or near_sanity(mark): continue
            if cls == "shadow" and (np.linalg.norm(c - mark.mean(0), axis=1) < 75).sum() < 2: continue        # among the lashes, or its place alone gives it away
            t0 = thirds(im, mark, soft)                                                # a soft shadow's flanks touch crossing lashes: judged by the median there
            if (np.median(t0) > 1.0 or max(t0) > 4 if cls == "shadow" else max(t0) > (1.0 if cls == "nothing" else 1.5)) or near_share(mark, L, 5, 28) > .12: continue                # nothing real may lie there already
            if mult and im[mark[:, 1].astype(int), mark[:, 0].astype(int)].min() < 42: continue       # nothing shows on the pupil
            if cls == "surface" and kind == "globe" and (dy(mark) < 25 or state == "closed"): continue
            lvl = float(np.median(im[mark[:, 1].astype(int), mark[:, 0].astype(int)])); base = lvl if mult else lvl - 24
            if cls != "nothing" and (base < 20 or dep > .8 * base): continue
            if cls != "nothing" and step(im, mark, soft) > .7 * dep: continue
            c0 = thirds(im, mark, soft); lane = track(F, a, C if (cls == "shadow" or kind == "globe") else P, bands=LANE)
            if len(lane) < 9: continue
            i0, i1 = min(lane), max(lane); ref = lane[a][:, 1].mean()
            if kind == "globe":
                eye = eye or eye_motion(F, a, y)
                if len(eye) < 9: continue
                i0, i1 = max(i0, min(eye)), min(i1, max(eye))
            G = []
            for i in range(i0, i1 + 1):
                J = F[i].astype(np.float32)
                if cls != "nothing":
                    Pi = cast(lane[i], hgt, src, rad) if cls == "shadow" else P + eye[i] if kind == "globe" else lane[i]; n = len(Pi); u = np.linspace(0, 1, n); tp = -np.log(1 - dep / base)
                    if cls == "shadow": r = hgt / hgt.mean(); s = sg * (.6 + .4 * r); a_ = tp * np.clip(1.3 - .3 * r, .4, 1.3); X = SY.splat([(Pi, np.full(n, 2.507), s, a_ * s / 1.3), (Pi, np.full(n, 2.507), 2.6 * s, .3 * a_ * 2.6 * s / 1.3)])
                    else: s = sg * (1 - .25 * u) if not mult else np.full(n, sg); a_ = tp * (1.1 - .5 * u) if not mult else tp * np.interp(u, [0, .15, .85, 1], [.3, 1, 1, .3]); X = SY.splat([(Pi, np.full(n, 2.507), s, a_ * s)])
                    if mult:
                        w = 1 - np.clip((J - 185) / 40, 0, 1)
                        if kind == "globe" or (cls == "shadow" and state != "closed"): w = w / (1 + np.exp((1 if cls == "shadow" and skin else -1) * (YY - y[None] - (lane[i][:, 1].mean() - ref) - 3) / 2))
                        J = J * (1 - w * (1 - np.exp(-X)))
                    else: T = np.exp(-X); J = J * T + 24 * (1 - T)
                G.append(np.clip(J + .5, 0, 255).astype(np.uint8))
            a2 = a - i0; c2 = thirds(G[a2], mark, soft)
            if cls == "near": mark = mark_
            if cls == "near" and (not I.inside(mark) or near_sanity(mark) or max(thirds(G[a2], mark)) > 1.5 or near_share(mark, L, 4, 28) > .12): continue
            if cls not in ("nothing", "near") and (min(c2) < 1.5 or np.median(c2) < 2.5 or np.median(np.subtract(c2, c0)) < 2.0): continue
            if any(np.linalg.norm(mark.mean(0) - o["tr"][o["a"]].mean(0)) < 60 for o in out): break
            it = I.finish(G, a2, mark, state=state, on=("skin" if skin else "eye") if cls == "shadow" else None, clip=f"p{g}", frame=int(g), region=R1.region(mark), known=True, kind=kind, source="planted", contrast=round(float(np.median(thirds(G[a2], mark, soft))), 1), depth=round(float(dep), 1), sigma=round(float(sg), 2), neighbours=int((np.linalg.norm(c - mark.mean(0), axis=1) < 75).sum()))
            if it: it["cls"] = cls; it["bin"] = kind; out.append(it); break
        if len(out) >= cap: break
    return out
QUOTA = {("lash", ""): 24, ("shadow", ""): 24, ("surface", "crease"): 8, ("surface", "globe"): 8, ("nothing", "along"): 8, ("nothing", "across"): 8, ("near", ""): 8}
def known(quota, seed, skip=(), cap=2, workers=2):
    B = [b for b in data()["bg"] if b[0] not in skip]; left = dict(quota); out = []; rng = np.random.default_rng(seed)
    with ProcessPoolExecutor(workers) as ex:
        for rnd in range(6):
            js = []
            for i, (g, s) in enumerate([B[j] for j in rng.permutation(len(B))]):
                ks = [k for k in left if left[k] > 0 and not (s == "closed" and k[1] == "globe")]; p = np.array([left[k] for k in ks], float)
                if ks: js.append((g, s, [ks[j] for j in rng.choice(len(ks), len(ks), replace=False, p=p / p.sum())], int(rng.integers(1 << 30)), 1))
            for R in ex.map(items_of, js):
                for it in R:
                    k = (it["cls"], it["bin"])
                    if left[k] > 0 and sum(o["meta"]["clip"] == it["meta"]["clip"] for o in out) < cap and not any(o["meta"]["clip"] == it["meta"]["clip"] and np.linalg.norm(o["tr"][o["a"]].mean(0) - it["tr"][it["a"]].mean(0)) < 60 for o in out): left[k] -= 1; out.append(it)
            print("pass", rnd, "missing", {str(k): v for k, v in left.items() if v}, flush=True)
            if not sum(left.values()): break
    return out, left
