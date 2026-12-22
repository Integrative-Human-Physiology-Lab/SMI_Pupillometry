"""v4 steps 2-3: per epoch with lid-borne streaks (v4_scan_streaks.py), in the GOGGLE frame (= geom_bn's rig frame: camera, LEDs
and the globe centre fixed; gaze only rotates the cornea, the sclera sphere the streaks lie on is gaze-invariant, so streak
points and lash points of every epoch are already in one goggle-fixed frame; the eye's position in the goggle is taken as
constant over the clip - checked by the pupil/limbus centres, within ~20 px):
  median of the +-15 frames registered on the nasal lash window (translation, phase correlation), lashes (lash_v3 detector
  settings) + defocus depth (focus 70 / 71, smoothed), streak points = lid-borne mask minus the 20 px band under the border
  (the margin shadow / meniscus, not lash shadows) and minus glints, control = non-streak sclera px in the same band.
  POINT-SOURCE coverage vote over source positions L = r * dir(az, el) about the globe centre (az + nasal, el + up, r 25-200 mm):
  every lash point's shadow cast from L onto the globe; score = streak px covered (4 px) - control px covered.
Combination: each epoch's map normalised by its maximum; AND-map = minimum over epochs, SUM-map = mean; peaks; bootstrap over
lashes (per epoch) on a local grid around the AND peak. usage: v4_epochs.py [workers=4]"""
import sys, os, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import geom_bn as G, lash_detect as LD, lash_depth as LDp, lash_v3_f531 as V3, lash_smooth as SM
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; CLIPNPY = f"{OUT}/_clip_LScratch_u8.npy"
EPOCHS = [130, 350, 1610, 531, 890, 1190]
AZ = np.arange(-90, 90.01, 3.0); EL = np.arange(-45, 45.01, 3.0); RS = np.array([25.0, 35.0, 50.0, 70.0, 100.0, 200.0])
def sdir(a, e): a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])

def median_stack(F0, sc):
    M = np.load(CLIPNPY, mmap_mode="r"); cx = sc["pupil"][0]; bx = np.array(sc["lidX"]); by = np.array(sc["lidY"])
    x0, x1 = int(cx + 250), int(min(cx + 680, 1440)); yb = float(np.interp((x0 + x1) / 2, bx, by)); y0, y1 = int(max(yb - 200, 5)), int(min(yb, 1070))
    Lg = lambda g: np.log(g.astype(np.float32) + 12.0); R = Lg(M[F0])[y0:y1, x0:x1]; win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F); S = []; regs = []
    for f in range(F0 - 15, F0 + 16):
        (dx, dy), resp = cv2.phaseCorrelate(R, Lg(M[f])[y0:y1, x0:x1], win)
        if abs(dx) > 8 or abs(dy) > 8 or resp < 0.2: regs.append((f, dx, dy, resp, False)); continue
        S.append(cv2.warpAffine(M[f].astype(np.float32), np.float32([[1, 0, -dx], [0, 1, -dy]]), (1451, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)); regs.append((f, dx, dy, resp, True))
    return np.median(S, 0).astype(np.float32), regs

def streak_sets(F0, sc, gm):
    m = np.load(f"{OUT}/mask_f{F0}.npy"); b = LD.BorderFn(sc["lidX"], sc["lidY"]); yy, xx = np.mgrid[0:1080, 0:1451]; bd = yy - b(xx)
    gl = cv2.dilate((gm > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m = m & (bd > 20) & ~gl; ys, xs = np.where(m)
    ctrl_zone = (bd > 20) & (bd < 120) & ~gl & (xx > sc["pupil"][0] + 250) & (np.hypot(xx - sc["pupil"][0], yy - sc["pupil"][1]) > 446) & ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # control: same count, same band
    cy_, cx_ = np.where(ctrl_zone); rng = np.random.default_rng(F0); k = rng.choice(len(cy_), min(len(cy_), max(len(ys), 500)), replace=False); ctrl = np.zeros_like(m); ctrl[cy_[k], cx_[k]] = True
    return m, ctrl, b

def cast_pt(Pl, L):
    d = Pl - L; d /= np.linalg.norm(d, axis=1, keepdims=True); out = np.full((len(Pl), 3), np.nan); best = np.full(len(Pl), np.inf)
    for c, r in ((np.zeros(3), G.SCL_R), (G.gaze_rot(G.DEFAULT_GAZE) @ np.array([0, 0, G.COR_Z]), G.COR_R)):
        oc = Pl - c; bq = (oc * d).sum(1); cc = (oc * oc).sum(1) - r * r; disc = bq * bq - cc; t = -bq - np.sqrt(np.maximum(disc, 0)); hit = (disc > 0) & (t > 0) & (t < best)
        out[hit] = Pl[hit] + t[hit, None] * d[hit]; best[hit] = t[hit]
    return out

class Scorer:
    def __init__(self, m, ctrl):
        ys, xs = np.where(m | ctrl); self.y0, self.x0 = max(ys.min() - 10, 0), max(xs.min() - 10, 0); self.y1, self.x1 = min(ys.max() + 11, 1080), min(xs.max() + 11, 1451)
        self.ms = np.where(m[self.y0:self.y1, self.x0:self.x1]); self.cs = np.where(ctrl[self.y0:self.y1, self.x0:self.x1]); self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    def __call__(self, Pl, L):
        Q = cast_pt(Pl, L); ok = np.all(np.isfinite(Q), 1)
        if not ok.any(): return 0.0, 0.0
        q, _ = G.proj(Q[ok]); qi = np.round(q).astype(int) - [self.x0, self.y0]; h, w = self.y1 - self.y0, self.x1 - self.x0
        inb = (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < w) & (qi[:, 1] < h)
        if not inb.any(): return 0.0, 0.0
        img = np.zeros((h, w), np.uint8); img[qi[inb, 1], qi[inb, 0]] = 1; img = cv2.dilate(img, self.k) > 0
        return float(img[self.ms].mean()), float(img[self.cs].mean())

def get_scan(F0):
    scan = {r["frame"]: r for r in json.load(open(f"{OUT}/scan.json"))}
    if F0 in scan and scan[F0]["ok"]: return scan[F0]
    p = f"{OUT}/scan_f{F0}.json"
    if not os.path.exists(p):
        import v4_scan_streaks as S; json.dump(S.one(F0), open(p, "w"))
    return json.load(open(p))
def run_epoch(F0):
    if os.path.exists(f"{OUT}/epoch_f{F0}.json"): return json.load(open(f"{OUT}/epoch_f{F0}.json"))
    sc = get_scan(F0)
    med, regs = median_stack(F0, sc); gm = np.clip(med, 0, 255).astype(np.uint8); np.save(f"{OUT}/median_f{F0}.npy", med)
    m, ctrl, b = streak_sets(F0, sc, gm); p = tuple(sc["pupil"]); cal = json.load(open(f"{LDp.OUT}/calibration.json"))
    lashes, yl = V3.detect_all(gm, b, p); res = {}; sco = Scorer(m, ctrl)
    ys, xs = np.where(m); Xs, _ = G.globe_hit(xs.astype(float), ys.astype(float)); cen = np.nanmean(Xs, 0)
    out = dict(frame=F0, registration=[[int(a), round(float(c), 2), round(float(d), 2), round(float(e), 3), bool(f)] for a, c, d, e, f in regs], n_lashes=len(lashes),
               n_rooted=int(sum(g <= LD.ROOT_TOL for _, _, g in lashes)), streak_px=int(m.sum()), control_px=int(ctrl.sum()), streak_centroid_mm=cen.tolist(), border_at_pupil=sc["border_at_pupil"], pupil=sc["pupil"], focus={})
    lash_dump = {}
    for f in (70.0, 71.0):
        R = V3.depth_for(lashes, gm, b, cal, f); us = [r for r in R if r["n_good"] >= 0.5 * len(r["q"])]
        Pl = np.vstack([r["P3"][1:] if r["l"]["rooted"] else r["P3"] for r in us]); lid = np.concatenate([[i] * (len(r["P3"]) - (1 if r["l"]["rooted"] else 0)) for i, r in enumerate(us)])
        S_ = np.zeros((len(AZ), len(EL), len(RS))); C_ = np.zeros_like(S_)
        for i, a in enumerate(AZ):
            for j, e in enumerate(EL):
                for k, r_ in enumerate(RS): S_[i, j, k], C_[i, j, k] = sco(Pl, r_ * sdir(a, e))
        np.savez_compressed(f"{OUT}/vote_f{F0}_focus{int(f)}.npz", S=S_, C=C_, Pl=Pl, lid=lid)
        D = S_ - C_; i, j, k = np.unravel_index(np.argmax(D), D.shape)
        out["focus"][str(f)] = dict(n_lashes_used=len(us), n_points=int(len(Pl)), peak=[float(AZ[i]), float(EL[j]), float(RS[k])], peak_score=float(D[i, j, k]), peak_streak=float(S_[i, j, k]), peak_control=float(C_[i, j, k]))
        lash_dump[str(f)] = [dict(px=r["q"].round(2).tolist(), xyz=r["P3"].round(3).tolist(), rooted=r["l"]["rooted"], length_mm=r["stats"]["length_mm"]) for r in R]
        print(F0, f, "lashes", len(us), "peak", out["focus"][str(f)]["peak"], "%.3f (%.2f vs %.2f)" % (D[i, j, k], S_[i, j, k], C_[i, j, k]), flush=True)
    json.dump(out, open(f"{OUT}/epoch_f{F0}.json", "w")); json.dump(lash_dump, open(f"{OUT}/lashes_f{F0}.json", "w"))
    return out

if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with Pool(nw) as pool: R = pool.map(run_epoch, EPOCHS, chunksize=1)
    json.dump(R, open(f"{OUT}/epochs_summary.json", "w"), indent=1)
