"""Collect the 'medium glint' (HOT_MIRROR: P1 glint of the image-left LED's image in the hot mirror; unsaturated, 160-190 grey) on
frames that already have a glint pair (pairs.py). RAW read-only, sequential decode, only the first FRAC of each recording (time
budget); up to NMAX frames. Window (image coords as stored: RIGHT flipped): from the NASAL glint (image-right in the
anatomical/flipped image), 0.12..0.27 of the pair separation toward the temporal glint, -25..+45 px vertically. HOT_MIRROR's
"same layout in image coordinates" was measured on RIG_REFIT crops, which are already flipped for right eyes: in raw right
frames the layout is mirrored (by eye: CL_060122a_R, BN_071622_R, LU_070622_R). Spot = brightest pixel; accepted if peak - window median >= 40 grey; position =
centroid of pixels >= (peak + median) / 2 within 6 px of the peak. Writes glints/<rid>_med.npz (g, x, y, peak, bg) full px.
Usage: python collect_med.py <rid> ..."""
import sys, time, numpy as np, cv2
from sessions import REC, OUT
FRAC = 0.45; NMAX = 600
def spot(gr, A, B):
    """A = the glint the medium glint is rigid with (raw image-right glint), B = the other glint"""
    s = B - A; L = np.linalg.norm(s); e = s / L; n = np.array([-e[1], e[0]])
    cen = A + 0.195 * s + np.array([0, 10.0]); x0, y0 = int(cen[0] - 0.09 * L - 30), int(cen[1] - 45); x1, y1 = int(cen[0] + 0.09 * L + 30), int(cen[1] + 45)
    x0, y0 = max(x0, 0), max(y0, 0); w = gr[y0:y1, x0:x1].astype(float)
    if w.size == 0: return None
    yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.stack([xx - A[0], yy - A[1]], -1); along = d @ e / L; across = d @ n * np.sign(n[1] if n[1] != 0 else 1)
    m = (along > 0.12) & (along < 0.27) & (np.abs(d[..., 1] - 0) < 1e9) & (yy - A[1] > -25) & (yy - A[1] < 45)
    if not m.any(): return None
    ww = np.where(m, w, -1); i = np.unravel_index(np.argmax(ww), ww.shape); pk = ww[i]; bg = float(np.median(w[m]))
    if pk - bg < 40: return None
    near = (np.hypot(yy - yy[i], xx - xx[i]) <= 6) & (w >= (pk + bg) / 2)
    return float(xx[near].mean()), float(yy[near].mean()), float(pk), bg
def run(rid):
    side, subj, parts = REC[rid]; P = np.load(OUT + "glints/%s_pairs.npz" % rid)["rows"]; P = P[np.isfinite(P[:, 5])]
    ntot = sum(n for _, _, n in parts); P = P[P[:, 0] < FRAC * ntot]; P = P[np.linspace(0, len(P) - 1, min(NMAX, len(P))).astype(int)] if len(P) else P
    want = {int(r[0]): r for r in P}; out = []; t0 = time.time(); g0 = 0; last = max(want) if want else -1
    for vid, cal, n in parts:
        if g0 > last: break
        if cal is None or not any(g0 <= g < g0 + n for g in want): g0 += n; continue
        cap = cv2.VideoCapture(vid); k = 0
        while g0 + k <= last:
            if not cap.grab(): break
            g = g0 + k; k += 1
            if g not in want: continue
            ok, fr = cap.retrieve(); gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if side == "R": gr = gr[:, ::-1]
            r = want[g]; GT, GN = r[5:7], r[7:9]
            A, B = GN, GT    # the NASAL glint in the anatomical (right: flipped) image, both units (checked by eye on flipped right frames)
            s = spot(gr, A, B)
            out.append([g] + (list(s) if s else [np.nan] * 4))
        cap.release(); g0 += n
    out = np.array(out, float); np.savez_compressed(OUT + "glints/%s_med.npz" % rid, rows=out, cols=np.array("g x y peak bg".split()))
    print(rid, "frames", len(out), "medium glint found", int(np.isfinite(out[:, 1]).sum()) if len(out) else 0, "%.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    for r in sys.argv[1:]: run(r)
