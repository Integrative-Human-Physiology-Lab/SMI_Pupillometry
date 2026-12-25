"""Known-truth items for round 0c (PREREG section 9 j), planted into real clips in which the lid moves against the eye.
 lash/fringe, lash/over_eye   follows the tracked shift and turn of a real lash, turning about its own root; among the lashes, or hanging over the eye
 shadow/eye      cast by a tracked real lash from a compact off-axis light onto the globe, recomputed in every frame; GATED
 shadow/skin     the same on the lid skin, where it moves with the lashes: descriptive only
 surface/eye     a vessel / iris line that moves with the eye (creases are gone: they looked and moved like lashes)
 nothing, near   as in round 0b, half of them over the eye
Every item, whatever its class: lid against eye >= 30 px over >= 13 frames. Every planted line: contrast / local noise >= 2; matched-filter snr >= 4 (shadow, surface) or >= 2 (lash: in 0b these were seen).
The eye motion that plants a line and the one that steadies the sheet come from two disjoint halves of the image features."""
import pickle, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rt_common import *
import rt_items as I, rt_round1 as R1, rt_frames as FR, rt_synth as SY, rt_plant as P, rt_motion as MO, rt_motion_data as MD
D = None; CN, SNR = 2.0, dict(lash=2.0, near=2.0, shadow=4.0, surface=4.0)
def data():
    global D
    if D is None: P.WORK = ROOT + "_work/"; D = pickle.load(open(ROOT + "_work/motion.pkl", "rb")); P.D = None; D["S"] = P.data()["S"]; P.D = None
    return D
def cn(im, L, off, rng):
    """contrast of the line over the spread of the same measure at places nearby: needs no truth, so it can be applied to any real line"""
    t = tang(L).mean(0); n = np.array([-t[1], t[0]]); z = []
    for _ in range(60):
        Q = L + n * rng.uniform(-90, 90) + t * rng.uniform(-60, 60)
        if Q.min() > 30 and Q[:, 0].max() < W - 30 and Q[:, 1].max() < H - 30: z.append(line_contrast(im, Q, off))
    return line_contrast(im, L, off) / max(1.4826 * np.median(np.abs(np.array(z) - np.median(z))), .5) if len(z) > 10 else 0.0
def snr(im, G, L, rng):
    t = im.astype(np.float32) - G.astype(np.float32); m = 40; x0, y0 = np.maximum(L.min(0).astype(int) - m, 0); x1, y1 = np.minimum(L.max(0).astype(int) + m, (W, H)); hp = lambda q: q - cv2.GaussianBlur(q, (0, 0), 20); t = hp(t[y0:y1, x0:x1]); X0, Y0, X1, Y1 = max(x0 - 125, 0), max(y0 - 95, 0), min(x1 + 125, W), min(y1 + 95, H); b = hp(im[Y0:Y1, X0:X1].astype(np.float32)); h, w = t.shape; z = []
    for _ in range(200):
        x, y = x0 - X0 + rng.integers(-120, 121), y0 - Y0 + rng.integers(-90, 91)
        if x >= 0 and y >= 0 and x + w <= b.shape[1] and y + h <= b.shape[0]: z.append(float((t * b[y:y + h, x:x + w]).sum()))
    return float((t * t).sum() / max(1.4826 * np.median(np.abs(np.array(z) - np.median(z))), 1e-6)) if len(z) > 30 else 0.0
def items_of(args):
    g, state, want, seed = args; Z = data(); rng = np.random.default_rng(seed); F = [Z["V"][g + d] for d in range(-FR.HALF, FR.HALF + 1)]; a = FR.HALF; im = F[a]; y = Z["M"][g]; S = Z["S"]
    L = R1.ridges(im, np.array([[70, 60], [W - 70, 60], [W - 70, H - 60], [70, H - 60]], float)); yy = lambda Q: y[np.clip(np.nan_to_num(Q[:, 0]).astype(int), 0, W - 1)]; dy = lambda Q: float(np.median(Q[:, 1] - yy(Q)))
    fr = [Q for Q in L if -190 < dy(Q) < 10]
    if len(fr) < 4: return []
    c = np.array([Q.mean(0) for Q in fr]); LS = np.array([s[:3] for s in S["lash"]]); ST = np.array([s[:2] for s in S["streak"]]); sp = LS[np.isfinite(LS[:, 2]), 2]; eyeA, eyeB = MO.eye_motion(F, a, y, 0), MO.eye_motion(F, a, y, 1); lanes = {}
    def lane(j):
        if j not in lanes: lanes[j] = track(F, a, P.arc(fr[j]) if P.arc(fr[j]) is not None else fr[j], max_step=60, bands=P.LANE)
        return lanes[j]
    why = {}
    def no(k): why[k] = why.get(k, 0) + 1
    for cls, kind in want:
        for _ in range(250 if cls == "shadow" else 80):
            j = int(rng.integers(len(fr))); C = fr[j]; t = tang(smooth(C)); m = len(C) // 2; ori = np.arctan2(t[m, 1], t[m, 0]); nv = np.array([-t[m, 1], t[m, 0]]) * rng.choice([-1, 1]); dep, sg = LS[rng.integers(len(LS)), :2]; soft = 9; mult = cls in ("shadow", "surface"); match = kind.endswith("_m"); over = kind.replace("_m", "") in ("over_eye", "eye"); skin = kind == "skin"; near = cls == "near"
            if match and cls != "shadow": dep, sg = ST[rng.integers(len(ST))]; soft = max(9, 2.4 * sg)          # width and depth of streaks for every type
            if cls == "shadow":
                C = P.arc(C)
                if C is None: no("no arc"); continue
                dep, sg = ST[rng.integers(len(ST))]; soft = max(9, 2.4 * sg); u = np.linspace(0, 1, len(C)); root = np.abs(C[[0, -1], 1] - yy(C[[0, -1]])).argmin(); u = u if root == 0 else 1 - u; hgt = .4 + rng.uniform(1, 2.8) * u; el, az = np.radians(rng.uniform(5, 55)), np.radians(rng.uniform(15, 60) * rng.choice([-1, 1])); src = 38 * np.array([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)]); rad = P.RG + 1.5 * skin
                Q = P.cast(C, hgt, src, rad); k = np.isfinite(Q).all(1) & np.r_[True, np.linalg.norm(np.diff(np.nan_to_num(Q, nan=1e6), axis=0), axis=1) < 4]; dl = np.nan_to_num(Q[:, 1]) - yy(Q); k &= (dl < -6) if skin else (dl > 8); e = np.flatnonzero(np.diff(np.r_[0, k, 0])); i0, i1 = max(zip(e[::2], e[1::2]), key=lambda q: q[1] - q[0], default=(0, 0))
                if i1 - i0 < 38: no("too little of it on the surface"); continue
                i0s, i1s = i0, i1; Q = Q[i0:i1]; v = np.unwrap(np.arctan2(*tang(Q).T[::-1]))
                if abs(v.max() - v.min()) > 1.9: no("folded"); continue
            elif cls == "surface": x0 = np.array([rng.uniform(120, W - 160), 0]); x0[1] = y[int(x0[0])] + rng.uniform(25, 200); Q = resample(move(P.rand_line(rng, rng.uniform(60, 150), .06), *x0, rot=rng.uniform(0, 180)), 1.0)
            else:
                B = S["shapes"][rng.integers(len(S["shapes"]))] * rng.uniform(.8, 1.2) * [rng.choice([-1, 1]), 1]; Q = P.turn(B, ori, rng, 12 if not over else 25); Q = resample(Q - Q.mean(0) + C[m] + nv * float(np.clip(rng.choice(sp), 8, 45)), 1.0)
                if over: Q = Q + (0, yy(Q).mean() - Q[:, 1].mean() + rng.uniform(20, 110))
            if Q.min() < 3 or Q[:, 0].max() > W - 4 or Q[:, 1].max() > H - 4: no("edge"); continue
            q = window(Q, rng.uniform(38, 110), rng)
            if length(q) < 38: no("short"); continue
            mark = smooth(q); mk = mark
            if near: n_ = tang(mark).mean(0); mk = move(mark, *(np.array([-n_[1], n_[0]]) * rng.choice([-1, 1]) * rng.uniform(8, 12)))
            if over and (mark[:, 1] - yy(mark)).min() < (-15 if cls != "surface" else 5): no("not over the eye"); continue
            if not over and dy(mark) > 10: no("not in the fringe"); continue
            if any(not I.inside(x) or R1.glare(im, x) or P.near_sanity(x) for x in (mark, mk)): no("edge / glare / sanity"); continue
            if im[mark[:, 1].astype(int), mark[:, 0].astype(int)].min() < 42 and (over or mult): no("pupil"); continue
            t0 = P.thirds(im, mark, soft)
            if (np.median(t0) > 1 or max(t0) > 4 if cls == "shadow" else max(t0) > (1. if cls == "nothing" else 1.5)) or near_share(mark, L, 5, 28) > .12: no("a real line lies there"); continue
            lvl = float(np.median(im[mark[:, 1].astype(int), mark[:, 0].astype(int)])); base = lvl if mult else lvl - 24
            if cls != "nothing" and (base < 20 or dep > .8 * base or P.step(im, mark, soft) > .7 * dep): no("too dark / on a step"); continue
            lid = MO.lid_motion(F, a, y, mk[:, 0].mean(), 1); ln = lane(j) if cls != "surface" else eyeA; k = sorted(set(lid) & set(eyeA) & set(eyeB) & set(ln)); i0 = i1 = a
            while i0 - 1 in k: i0 -= 1
            while i1 + 1 in k: i1 += 1
            K = range(i0, i1 + 1); root = Q[[0, -1]][np.abs(Q[[0, -1], 1] - yy(Q[[0, -1]])).argmin()]
            if len(K) < 13: no("tracks too short"); continue
            if match: n_ = int(rng.integers(13, len(K) + 1)); b0 = int(rng.integers(max(i0, a - n_ + 1), min(a, i1 - n_ + 1) + 1)); K = range(b0, b0 + n_)          # the marked moment anywhere in the clip, as for real streaks
            if MO.rng2([lid[i] - eyeB[i] for i in K]) < MD.MINMOVE: no("too little motion"); continue
            G, pos = {}, {}
            for i in K:
                J = F[i].astype(np.float32); Pi = P.cast(ln[i], hgt, src, rad) if cls == "shadow" else Q0(Q, root, ln, i, a) if cls != "surface" else Q + eyeA[i]
                if cls == "shadow": pos[i] = np.nanmean(Pi[i0s:i1s], 0)
                else: pos[i] = Pi.mean(0)
                if cls != "nothing":
                    n = len(Pi); u = np.linspace(0, 1, n); tp = -np.log(1 - dep / base)
                    if cls == "shadow": r = hgt / hgt.mean(); s = sg * (.6 + .4 * r); a_ = tp * np.clip(1.3 - .3 * r, .4, 1.3); X = SY.splat([(Pi, np.full(n, 2.507), s, a_ * s / 1.3), (Pi, np.full(n, 2.507), 2.6 * s, .3 * a_ * 2.6 * s / 1.3)])
                    else: s = np.full(n, sg) if mult else sg * (1 - .25 * u); a_ = tp * np.interp(u, [0, .15, .85, 1], [.3, 1, 1, .3]) if mult else tp * (1.1 - .5 * u); X = SY.splat([(Pi, np.full(n, 2.507), s, a_ * s)])
                    if mult: w = 1 - np.clip((J - 185) / 40, 0, 1); w = w / (1 + np.exp(np.clip((1 if skin else -1) * (YY - y[None] - lid[i][1] - 3) / 2, -50, 50))); J = J * (1 - w * (1 - np.exp(-X)))
                    else: T = np.exp(-X); J = J * T + 24 * (1 - T)
                G[i] = np.clip(J + .5, 0, 255).astype(np.uint8)
            z = P.thirds(G[a], mk, soft)
            if near and (max(z) > 1.5 or near_share(mk, L, 4, 28) > .12): no("near on a line"); continue
            v1 = cn(G[a], mark, soft, rng); v2 = snr(im, G[a], mark, rng) if cls != "nothing" else 0.
            if cls != "nothing" and (min(P.thirds(G[a], mark, soft)) < 1.5 or v1 < CN or v2 < SNR[cls]): no("not visible enough"); continue
            dv = lambda M: MO.rng2([pos[i] - M[i] for i in K]); ids = MO.moments({i: lid[i] for i in K}, eyeB, a) if len(K) >= 5 else None
            return [dict(F=G, a=a, tr={a: mk}, ids=ids, lid={i: lid[i] for i in K}, eye={i: eyeB[i] for i in K}, cls=cls, bin=kind, meta=dict(clip=f"m{g}", frame=int(g), state=state, region=R1.region(mk), known=True, gated=kind != "skin", kind=kind, source="planted, motion clip", contrast=round(float(np.median(z)), 1), depth=round(float(dep), 1), sigma=round(float(sg), 2), cn=round(float(v1), 2), snr=round(float(v2), 2), lid_vs_eye=round(MO.rng2([lid[i] - eyeB[i] for i in K]), 1), vs_lid=round(dv(lid), 1), vs_eye=round(dv(eyeB), 1), frames=len(K), neighbours=int((np.linalg.norm(c - mk.mean(0), axis=1) < 75).sum())))]
    if "--why" in sys.argv: print(g, want, why, flush=True)
    return []
YY = np.arange(H, dtype=np.float32)[:, None]
def Q0(Q, root, ln, i, a):
    """the hair Q moves with the nearest point of the tracked real lash and turns with it about its OWN root (no stretching: a turn or scale
    applied about the distant host would throw the hair sideways)"""
    A, B = ln[a], ln[i]; za, zb = (A - A.mean(0)) @ [1, 1j], (B - B.mean(0)) @ [1, 1j]; m = np.conj(za) @ zb; m /= abs(m); p = np.linalg.norm(A - root, axis=1).argmin(); q = ((Q - root) @ [1, 1j]) * m; return np.c_[q.real, q.imag] + root + B[p] - A[p]
QUOTA = {("lash", "fringe"): 12, ("lash", "over_eye"): 12, ("shadow", "eye"): 24, ("shadow", "skin"): 8, ("surface", "eye"): 16, ("nothing", "fringe"): 8, ("nothing", "over_eye"): 8, ("near", "fringe"): 4, ("near", "over_eye"): 4}
def known(quota, seed, skip=(), cap=2, workers=2, passes=16):
    B = [b for b in data()["bg"] if b[0] not in skip]; left = dict(quota); out = []; rng = np.random.default_rng(seed)
    with ProcessPoolExecutor(workers) as ex:
        for r in range(passes):
            js = []
            for j in rng.permutation(len(B)):
                ks = [k for k in left if left[k] > 0]
                if ks and sum(o["meta"]["frame"] == B[j][0] for o in out) < cap: p = np.array([left[k] for k in ks], float); js.append((*B[j], [ks[i] for i in rng.choice(len(ks), len(ks), replace=False, p=p / p.sum())], int(rng.integers(1 << 30))))
            for R in ex.map(items_of, js[:3 * sum(left.values()) + 4]):
                for it in R:
                    k = (it["cls"], it["bin"]); pa = it["tr"][it["a"]].mean(0)
                    if left[k] > 0 and not any(o["meta"]["clip"] == it["meta"]["clip"] and np.linalg.norm(o["tr"][o["a"]].mean(0) - pa) < 60 for o in out): left[k] -= 1; out.append(it)
            print("pass", r, "missing", {str(k): v for k, v in left.items() if v}, flush=True)
            if not sum(left.values()): break
    return out, left
