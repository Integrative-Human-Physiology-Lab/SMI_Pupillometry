"""Puzzle 4 (pixel aspect differs between recorders: LEFT picture 1452.3 px wide, RIGHT 1440.0). The left camera always fed the
left Cloner (V0215) and the right camera the REC recorder, so camera and recorder are confounded in the session videos.
Break the confound with the goggle-off TEST videos: identify which CAMERA each test shows by its sensor fixed pattern (defect blobs),
and measure the picture width it was recorded at.
- LEFT-camera pattern: HOT_MIRROR fixed_pattern 'fine' (10 LEFT sessions, picture px = full - 235, 1451 wide).
- RIGHT-camera pattern: median of the RIG_REFIT right-eye crops (all sessions, flipped back to raw), high-passed the same way.
- Each test video's median frame (HOT_MIRROR _scratch/flat_*.npz) is high-passed (frame - 9 px median) and correlated with each
  camera pattern resampled to the test video's own picture width (both scalings tried: 1440 and 1452.3), on the 1-px-scale
  defect structure. Picture width = sub-pixel black-border edges of the mean frame (AUDIT a1 method: half-level crossings).
-> PUZZLES/p4/par.json"""
import glob, os, json, numpy as np, cv2
HM = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/"; RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/crops/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p4/"; os.makedirs(OUT, exist_ok=True)
def hp(a): a = a.astype(np.float32); return a - cv2.medianBlur(np.clip(a, 0, 255).astype(np.uint8), 9).astype(np.float32)
def edges(img):
    col = np.median(img[200:880], 0); lv = 0.5 * (np.percentile(col[800:1100], 50) + col[:150].mean()); x = np.arange(1920)
    l = np.where(col > lv)[0][0]; r = np.where(col > lv)[0][-1]
    fl = l - 1 + (lv - col[l - 1]) / (col[l] - col[l - 1]); fr = r + (col[r] - lv) / (col[r] - col[r + 1]); return float(fl), float(fr)
L = np.nan_to_num(np.load(HM + "fixed_pattern.npz")["fine"].astype(np.float32))          # LEFT camera, picture coords, width 1451
Rs = [np.load(f)[k][:, ::-1] for f in glob.glob(RR + "*_R.npz") for k in np.load(f).files]  # right crops flipped back to raw
Rpat = hp(np.median(np.array(Rs, np.float32), 0)) if Rs else None
def score(test_hp, pat, x0, width_src, width_dst):
    """resample pattern horizontally from width_src to width_dst about its picture centre, place at x0; correlation on |pattern| > 6"""
    H, W = pat.shape; s = width_dst / width_src; M = np.float32([[s, 0, 0], [0, 1, 0]]); P = cv2.warpAffine(pat, M, (int(W * s) + 2, H), flags=cv2.INTER_LINEAR)
    best = np.nan
    for dx in range(-10, 11):     # small placement search (pattern origins differ by a few px between sources)
        a = int(round(x0)) + dx
        if a < 0: continue
        T = test_hp[:, a:a + P.shape[1]]; n = min(T.shape[1], P.shape[1]); Tn, Pn = T[:, :n], P[:, :n]; m = np.abs(Pn) > 6
        if m.sum() > 50:
            c = float(np.corrcoef(Tn[m], Pn[m])[0, 1]); best = c if not np.isfinite(best) or c > best else best
    return best
res = {}
for f in sorted(glob.glob(HM + "flat_*.npz")):
    z = np.load(f); name = os.path.basename(f)[5:-4]; mean = z["mean"]; med = z["median"]
    try: xl, xr = edges(mean)
    except Exception: xl, xr = np.nan, np.nan
    T = hp(med); o = dict(n=int(z["n"]), x_left=round(xl, 2), x_right=round(xr, 2), width=round(xr - xl, 2), recorder="REC (right type)" if "REC" in name else "V021x (left type)")
    for pn, pat, wsrc in (("LEFTcam", L, 1452.3), ("RIGHTcam", Rpat, 1440.0)):
        if pat is None: continue
        for wd in (1452.3, 1440.0): o["corr_%s_as%.0f" % (pn, wd)] = round(score(T, pat, (xl if np.isfinite(xl) else 235) - 0.5, wsrc, wd), 3)
    res[name] = o; print(name, json.dumps(o), flush=True)
json.dump(res, open(OUT + "par.json", "w"), indent=1)
