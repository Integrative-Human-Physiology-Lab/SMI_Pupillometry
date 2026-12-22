"""Upper-lid margin check sheet: per frame REAL | model shots (render size -> 1451x1080, flipped to picture orientation), crop
around the upper border, the measured border (green) drawn on every panel; plus per-frame numbers: the grey profile across the
border at the pupil column +- 60 px (median over 41 columns) for real and each model shot, and the darkest 10-px band
between border-10 and border+60 (the 'black band' metric). usage: margin_compare.py job_dir input.json out.png shot1,shot2,..
(shots = filename suffixes, e.g. full,nolash,full_raster)"""
import sys, json, numpy as np, cv2
jd, ji, outp, shots = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; J = json.load(open(ji))
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = z["crop"][:2]
    full = np.zeros((1080, 1451), np.uint8); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def model(f, s):
    im = cv2.imread(f"{jd}/seed00/f{f:05d}_{s}.png", 0); return None if im is None else cv2.flip(cv2.resize(im, (1451, 1080), interpolation=cv2.INTER_CUBIC), 1)
rows = []; stats = {}
for fr in J["frames"]:
    f = fr["frame"]; xs = np.array(fr["lidX"]); ys = np.array(fr["lidY"]); cx = fr["pupilX"]; yb = float(np.interp(cx, xs, ys))
    ims = [("real", real(f))] + [(s, model(f, s)) for s in shots]; panels = []; st = {}
    for nm, a in ims:
        if a is None: continue
        cols = np.arange(int(cx) - 60, int(cx) + 61, 3); prof = []
        for dy in range(-120, 121):
            prof.append(float(np.median([a[int(np.clip(np.interp(c, xs, ys) + dy, 0, 1079)), c] for c in cols])))
        prof = np.array(prof); band = np.convolve(prof[110:190], np.ones(10) / 10, "valid")   # border-10 .. border+70
        st[nm] = dict(above_mean=float(prof[40:110].mean()), below_mean=float(prof[130:200].mean()), darkest_band=float(band.min()), darkest_at=int(np.argmin(band)) - 10 + 5, profile_every5=[round(v, 1) for v in prof[::5]])
        c = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR); cv2.polylines(c, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 255, 0), 1)
        y0 = int(max(0, yb - 170)); crop = c[y0:y0 + 330, int(cx) - 330:int(cx) + 330].copy()
        cv2.putText(crop, f"f{f} {nm}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2); panels.append(crop)
    h = min(p.shape[0] for p in panels); rows.append(np.hstack([p[:h] for p in panels])); stats[f] = st
W = max(r.shape[1] for r in rows); sheet = np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows])
cv2.imwrite(outp, sheet); json.dump(stats, open(outp.replace(".png", ".json"), "w"), indent=1)
for f, st in stats.items():
    print(f, "  ".join(f"{k}: above {v['above_mean']:.0f} below {v['below_mean']:.0f} darkest10px {v['darkest_band']:.0f}@{v['darkest_at']:+d}" for k, v in st.items()))
