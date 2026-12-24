"""Step 0e: lid ANGULAR SPEED per frame around every closure > 1 s, from the motion of the PRETARSAL skin (rigid with the tarsal
plate and the margin), not from a border row. q4 cache (full px / 4), Farneback flow g-1 -> g.
  ROI per frame: q4 columns 120..360, the 16 q4 rows (64 full px) directly above the cl1 border of each strip (lid side).
  v = median vertical flow in the ROI (full px / frame); omega = v / 15.5 px/deg (geom_bn, lid-skin sphere r 13.36 mm, centre
  column, margin elevations -20..+20 deg; 10.4 px/deg at -40 deg, so near the closed rest the angle is UNDER-estimated by <= 1/3).
  sharpness: var of the Laplacian in the ROI / its median over the window (motion blur lowers it).
  sharp frame: |omega| < 0.5 deg/frame AND sharpness >= 0.6 (streak < 3 px at e 0.38).
Cumulative lid angle = integral of omega from the closed rest (sign: + opens). Writes lid_flow.npz + lid_flow.json:
per closure the lid angle range covered by sharp frames on the closing side and the opening side, and the size of the
fast gap between them."""
import numpy as np, cv2, json, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
Q = np.load(FULLREC + "q4_gray.npy", mmap_mode="r"); z = np.load(OUT + "closure_frames.npz"); BS = z["border_strips_q4"]
J = json.load(open(OUT + "closures.json")); EX = (13097, 71824)        # no-eye images (goggle off / object), checked by eye
PXDEG = 15.5
def roi_mask(g):
    m = np.zeros((270, 480), bool)
    for i, a in enumerate(range(120, 330, 30)):
        b = int(BS[g, i]);
        if 20 <= b <= 262: m[max(0, b - 18):b - 2, a:a + 30] = True
    return m
res = []; store = {}
for e in J["closures_over_1s"]:
    s, t = e["start"], e["end"]
    if s in EX: continue
    seg = np.arange(s - 60, t + 61); prev = None; V = []; S = []
    for g in seg:
        im = np.array(Q[g]).astype(np.uint8); m = roi_mask(g)
        if prev is not None and m.sum() > 50:
            f = cv2.calcOpticalFlowFarneback(prev, im, None, 0.5, 3, 15, 3, 5, 1.1, 0)
            V.append(float(np.median(f[..., 1][m])) * 4)
        else: V.append(np.nan)
        lap = cv2.Laplacian(cv2.GaussianBlur(im, (0, 0), 0.7), cv2.CV_32F); S.append(float(lap[m].var()) if m.sum() > 50 else np.nan)
        prev = im
    V = np.array(V); S = np.array(S); S = S / np.nanmedian(S); om = -V / PXDEG          # down = closing = negative
    sharp = (np.abs(om) < 0.5) & (S >= 0.6)
    ang = np.nancumsum(np.nan_to_num(om)); ang -= np.median(ang[(seg >= s) & (seg <= t)])   # 0 = closed rest
    store[str(s)] = dict(frames=seg, omega=om, sharpness=S, sharp=sharp, angle=ang)
    def side(sel):
        a = ang[sel & sharp]; return [round(float(a.min()), 1), round(float(a.max()), 1)] if len(a) else None
    pre = seg < s; post = seg > t
    fast = ~sharp & (seg >= s - 60) & (seg <= t + 60)
    out = dict(where=e["where"], start=int(s), end=int(t), seconds=e["seconds"],
               total_rotation_closing_deg=round(float(ang[pre].max()), 1), total_rotation_opening_deg=round(float(ang[post].max()), 1),
               sharp_angle_range_closing=side(pre), sharp_angle_range_opening=side(post),
               closing_peak_speed=round(float(np.nanmax(np.abs(om[pre]))), 2), opening_peak_speed=round(float(np.nanmax(np.abs(om[post]))), 2),
               n_fast_frames_closing=int((fast & pre).sum()), n_fast_frames_opening=int((fast & post).sum()))
    # the largest fast gap: angular extent traversed only by non-sharp frames
    for nm, sel in (("closing", pre), ("opening", post)):
        a = np.sort(ang[sel & sharp]); out[f"largest_sharp_gap_{nm}_deg"] = round(float(np.diff(a).max()), 1) if len(a) > 1 else None
    res.append(out)
np.savez_compressed(OUT + "lid_flow.npz", **{k + "_" + kk: v for k, d in store.items() for kk, v in d.items()})
json.dump(dict(note=__doc__, closures=res), open(OUT + "lid_flow.json", "w"), indent=1)
for r in res: print(json.dumps(r))
