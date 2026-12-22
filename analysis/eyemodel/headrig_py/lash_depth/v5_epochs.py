"""v5 steps 2-3: epochs from ANY BN_070622 LEFT clip (v5_scan_clips.py) -> lashes (v3 detector + CANTHUS strands, rooted when
an end is within 45 px of the lash line) + defocus depth (focus 70 / 71) + point-source vote in the goggle frame, with the
epoch's GAZE applied to the cornea (G.DEFAULT_GAZE from the pupil-blob shift vs f531 of L Scratch, which is gaze 0 by the lash
job's convention: gaze = -asin(d / 68.9 px/mm / 10.5 mm) per axis). Eye position in the goggle assumed fixed; the glint midpoint
(goggle-fixed LEDs) is recorded per epoch to flag head-in-goggle shifts.
Writes v4/v5_<clip>_f<frame>_{epoch.json, vote_focus70.npz, vote_focus71.npz, lashes.json, median.npy, mask.npy}.
usage: v5_epochs.py epochs.json [workers=4]   (epochs.json: [[clip_name, frame], ...])"""
import sys, os, json, numpy as np, cv2, collections
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import geom_bn as G, lash_detect as LD, lash_depth as LDp, lash_v3_f531 as V3, v4_epochs as E4, v5_scan_clips as SC, v4_scan_streaks as S
from skimage.filters import sato
from skimage.morphology import skeletonize
OUT = E4.OUT; CLIPDIR = SC.CLIPDIR; P531 = np.array([566.0157760354748, 505.9170767432645]); PXMM = 68.9
def key(clip, F0): return f"v5_{clip}_f{F0}"
def window(clip, F0):
    p = f"{OUT}/_win_{clip}_f{F0}.npy"
    if os.path.exists(p): return np.load(p)
    cap = cv2.VideoCapture(f"{CLIPDIR}/{clip}.mp4"); W = []; i = 0
    while i <= F0 + SC.HW:
        ok, im = cap.read()
        if not ok: break
        if i >= F0 - SC.HW: W.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, SC.X0:SC.X0 + 1451])
        i += 1
    W = np.array(W, np.uint8); np.save(p, W); return W
_REF = None
def pose_of(sc):
    """eye rotation (gaze, deg) and translation in the goggle (mm, eye frame) vs L Scratch f530 (the lash job's reference pose):
    the virtual pupil (~9.9 mm from the globe centre) moves T + 9.9 th, the corneal glints (goggle-fixed LEDs, ~ the cornea's
    centre of curvature, 5.96 mm) move T + 5.96 th. Falls back to pupil-only gaze when the glints are missing."""
    global _REF
    if _REF is None:
        LS = json.load(open(f"{OUT}/scan_BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json")); r = [x for x in LS["refs"] if x["frame"] == 530][0]; _REF = (np.array(r["pupil"][:2]), np.mean(r["glints"], 0))
    if not sc.get("glints"): return gaze_of(sc["pupil"]), (0.0, 0.0, 0.0)
    dp = (np.array(sc["pupil"][:2]) - _REF[0]) / PXMM; dg = (np.mean(sc["glints"], 0) - _REF[1]) / PXMM; th = (dp - dg) / (9.9 - 5.96); T = dg - 5.96 * th
    return (float(-np.degrees(th[0])), float(-np.degrees(th[1]))), (float(-T[0]), float(-T[1]), 0.0)   # picture x right / y down = world -x / -y
def gaze_of(pupil):
    d = (np.array(pupil[:2]) - P531) / PXMM / 10.5; return (float(-np.degrees(np.arcsin(np.clip(d[0], -0.9, 0.9)))), float(-np.degrees(np.arcsin(np.clip(d[1], -0.9, 0.9)))))
def canthus(gm, b, p, yl, existing):
    cx = p[0]; x0, x1 = int(cx + 545), int(min(cx + 775, 1440)); yb = float(b(cx + 600)); y0, y1 = int(max(yb - 140, 5)), int(min(yb + 160, 1075))
    if x1 - x0 < 60: return []
    L = np.log(gm[y0:y1, x0:x1].astype(np.float32) + 12.0); L = (L - L.min()) / (L.max() - L.min() + 1e-9); Sm = np.max([sato(L, sigmas=[s], black_ridges=True) for s in (2, 3, 4, 6)], 0)
    g = gm[y0:y1, x0:x1]; gl = cv2.dilate(((g > 200) | (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 35)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    sk = skeletonize((Sm > np.percentile(Sm[~gl], 80)) & ~gl).astype(np.uint8); nb = (cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - 1) * sk; core = sk.copy(); core[nb >= 3] = 0
    n, lab = cv2.connectedComponents(core, connectivity=8); pcs = [LD.walk(np.c_[np.where(lab == k)[1], np.where(lab == k)[0]]) for k in range(1, n) if (lab == k).sum() >= 15]
    used = np.zeros(len(pcs), bool); out = []
    for s0 in np.argsort([-len(q) for q in pcs]):
        if used[s0]: continue
        used[s0] = True; C = [pcs[s0]]
        for side in (0, 1):
            while True:
                cur = C[-1] if side == 0 else C[0]; end = cur[-1] if side == 0 else cur[0]; prev = cur[max(len(cur) - 8, 0)] if side == 0 else cur[min(7, len(cur) - 1)]
                td = (end - prev) / (np.hypot(*(end - prev)) + 1e-9); best = None
                for j, q in enumerate(pcs):
                    if used[j]: continue
                    for qq in (q, q[::-1]):
                        gap = np.hypot(*(qq[0] - end))
                        if gap > 20: continue
                        qd = qq[min(len(qq) - 1, 7)] - qq[0]; qd /= np.hypot(*qd) + 1e-9
                        if td @ qd < np.cos(np.radians(50)): continue
                        if best is None or gap < best[0]: best = (gap, j, qq)
                if best is None: break
                used[best[1]] = True
                if side == 0: C.append(best[2])
                else: C.insert(0, best[2][::-1])
        P_ = np.vstack(C) + [x0, y0]
        if len(P_) < 40: continue
        if existing[P_[:, 1].astype(int).clip(0, 1079), P_[:, 0].astype(int).clip(0, 1450)].mean() > 0.5: continue
        dl = lambda q: abs(q[1] - np.interp(q[0], np.arange(len(yl)), yl))
        if dl(P_[-1]) < dl(P_[0]): P_ = P_[::-1]
        x0r = int(np.clip(round(P_[0, 0]), 0, len(yl) - 1)); gap = float(dl(P_[0]))
        if np.isfinite(gap): out.append((P_.astype(float), x0r, gap))
    return out
def run(item):
    clip, F0 = item; k = key(clip, F0)
    if os.path.exists(f"{OUT}/{k}_epoch.json"): return json.load(open(f"{OUT}/{k}_epoch.json"))
    W = window(clip, F0); DEF = S.defects(); buf = collections.OrderedDict((F0 - SC.HW + i, S.fill(W[i], DEF)) for i in range(len(W)))
    sc, mask = SC.core(F0, buf, DEF, return_mask=True)
    if not sc["ok"]: return dict(clip=clip, frame=F0, ok=False, why=sc.get("why"))
    gz, T = pose_of(sc); G.DEFAULT_GAZE = gz; G.set_eye_translation(T); Tv = np.array(T)
    cx = sc["pupil"][0]; bx = np.array(sc["lidX"]); by = np.array(sc["lidY"]); xr0, xr1 = int(cx + 250), int(min(cx + 680, 1440)); yb = float(np.interp((xr0 + xr1) / 2, bx, by)); yr0, yr1 = int(max(yb - 200, 5)), int(min(yb, 1070))
    Lg = lambda g: np.log(g.astype(np.float32) + 12.0); R0 = Lg(buf[F0])[yr0:yr1, xr0:xr1]; win = cv2.createHanningWindow((xr1 - xr0, yr1 - yr0), cv2.CV_32F); St = []
    for t, g in buf.items():
        (dx, dy), resp = cv2.phaseCorrelate(R0, Lg(g)[yr0:yr1, xr0:xr1], win)
        if abs(dx) <= 8 and abs(dy) <= 8 and resp >= 0.2: St.append(cv2.warpAffine(g, np.float32([[1, 0, -dx], [0, 1, -dy]]), (1451, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    med = np.median(St, 0).astype(np.float32); gm = np.clip(med, 0, 255).astype(np.uint8); np.save(f"{OUT}/{k}_median.npy", med)
    b = LD.BorderFn(sc["lidX"], sc["lidY"]); yy, xx = np.mgrid[0:1080, 0:1451]; bd = yy - b(xx); glm = cv2.dilate((gm > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m = mask & (bd > 20) & ~glm; np.save(f"{OUT}/{k}_mask.npy", m)
    ctrl_zone = (bd > 20) & (bd < 120) & ~glm & (xx > cx + 250) & (np.hypot(xx - cx, yy - sc["pupil"][1]) > 446) & ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cy_, cx_ = np.where(ctrl_zone); rng = np.random.default_rng(F0); kk = rng.choice(len(cy_), min(len(cy_), max(int(m.sum()), 500)), replace=False); ctrl = np.zeros_like(m); ctrl[cy_[kk], cx_[kk]] = True; np.save(f"{OUT}/{k}_ctrl.npy", ctrl)
    p = tuple(sc["pupil"]); cal = json.load(open(f"{LDp.OUT}/calibration.json")); lashes, yl = V3.detect_all(gm, b, p)
    occ = np.zeros(gm.shape, np.uint8)
    for P_, _, _ in lashes: cv2.polylines(occ, [P_.astype(np.int32)], False, 1, 7)
    can = canthus(gm, b, p, yl, occ); lashes = lashes + can
    sco = E4.Scorer(m, ctrl); out = dict(clip=clip, frame=F0, ok=True, gaze_deg=list(G.DEFAULT_GAZE), eye_translation_mm=list(T), pupil=sc["pupil"], glints=sc.get("glints"), border_at_pupil=sc["border_at_pupil"],
                                        n_lashes=len(lashes), n_canthus=len(can), n_rooted=int(sum(g_ <= LD.ROOT_TOL for _, _, g_ in lashes)), streak_px=int(m.sum()), focus={})
    dump = {}
    for f in (70.0, 71.0):
        Rr = V3.depth_for(lashes, gm, b, cal, f); us = [r for r in Rr if r["n_good"] >= 0.5 * len(r["q"])]
        if not us: continue
        Pl = np.vstack([r["P3"][1:] if r["l"]["rooted"] else r["P3"] for r in us]); lid = np.concatenate([[i] * (len(r["P3"]) - (1 if r["l"]["rooted"] else 0)) for i, r in enumerate(us)])
        qs = np.vstack([r["q"] for r in us])   # picture px of the same points (rooted polylines start with the root A, not a detected px)
        S_ = np.zeros((len(E4.AZ), len(E4.EL), len(E4.RS))); C_ = np.zeros_like(S_)
        for i, a in enumerate(E4.AZ):
            for j, e in enumerate(E4.EL):
                for kk_, r_ in enumerate(E4.RS): S_[i, j, kk_], C_[i, j, kk_] = sco(Pl, r_ * E4.sdir(a, e) - Tv)
        np.savez_compressed(f"{OUT}/{k}_vote_focus{int(f)}.npz", S=S_, C=C_, Pl=Pl, lid=lid, qs=qs)
        D = S_ - C_; i, j, kk_ = np.unravel_index(np.argmax(D), D.shape)
        out["focus"][str(f)] = dict(n_lashes_used=len(us), n_points=int(len(Pl)), peak=[float(E4.AZ[i]), float(E4.EL[j]), float(E4.RS[kk_])], peak_score=float(D[i, j, kk_]))
        dump[str(f)] = [dict(px=r["q"].round(2).tolist(), xyz=r["P3"].round(3).tolist(), rooted=r["l"]["rooted"], canthus=bool(ii >= len(lashes) - len(can)), length_mm=r["stats"]["length_mm"]) for ii, r in enumerate(Rr)]
    json.dump(out, open(f"{OUT}/{k}_epoch.json", "w")); json.dump(dict(px_coords="picture px (full-frame x = px + 235)", lashes=dump), open(f"{OUT}/{k}_lashes.json", "w"))
    print(clip[38:], F0, "gaze", np.round(G.DEFAULT_GAZE, 1), "T", np.round(T, 2), "lashes", len(lashes), "canthus", len(can), {f_: v["peak"] for f_, v in out["focus"].items()}, flush=True); return out
if __name__ == "__main__":
    items = [tuple(x) for x in json.load(open(sys.argv[1]))]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    with Pool(nw) as pool: R = pool.map(run, items, chunksize=1)
    json.dump(R, open(f"{OUT}/v5_epochs_summary.json", "w"), indent=1)
