"""lash_synth/ls_realcmp.py -- LOCAL, CPU: the same real-frame metrics for several LashNet weight sets (phase2 / v3 / v3da).
  BN_070622 LEFT raw 48683-48689: mean alpha on the pupil FLOOR (disc < 0.8 r_pupil; sensor structure, no lash crosses there);
  WT LEFT window frames 12-240: alpha ALONG the 295 deg lash vs the IRIS BACKGROUND in the same annulus.
    lash mask = white top-hat (9 px) > 6 grey, thin (opening by 3 px removes it), in the sector 255-325 deg, radius 0.8-1.7 r_pupil;
    background = same sector / annulus, outside the pupil, minus the lash mask dilated by 4 px.
Also writes a side-by-side figure real/phone/5_realcmp.png (RAW | alpha per weight set, true pixels).
Nothing here leaves the machine; Valentin's sanity features are not used.
    python ls_realcmp.py --tags phase2,v3,v3da"""
import os, sys, json, math, argparse, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--tags", default="phase2,v3,v3da"); a = ap.parse_args()
import torch; import ls_nets as N
torch.set_num_threads(6); IS = "D:/Komisaruk_Lab/Iris Study/"; W8 = IS + "LASH_SYNTH/weights/"
FR = IS + "LASH_MATCH/montecarlo_v2/frames/g%d.png"; rd = lambda g: cv2.imread(FR % g, cv2.IMREAD_GRAYSCALE).astype(np.float32)
V = np.load(IS + "PUPIL_POSTERIOR/cache/WT_L_orig.npy", mmap_mode="r")
def pupil(img, guess=None, rad=None):
    g = cv2.GaussianBlur(img, (0, 0), 2)
    roi = np.ones_like(g, bool) if guess is None else (np.hypot(*np.mgrid[:g.shape[0], :g.shape[1]][::-1] - np.asarray(guess)[:, None, None]) < rad)
    m = (g < np.percentile(g[roi], 2) + 12) & roi; n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8)); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return cen[k], math.sqrt(st[k, cv2.CC_STAT_AREA] / math.pi)
def alpha_of(A, tri):
    x = torch.tensor(np.stack(tri), dtype=torch.float32)[None]
    with torch.no_grad(): return N.tile_apply(lambda t: {"alpha": A(t)["alpha"]}, x, tile=512, ov=96)["alpha"].numpy()
res = {}; figs = {}
c0, r0 = pupil(rd(48686))
for tag in a.tags.split(","):
    f = W8 + f"lashnet_{tag}.pt"
    if not os.path.exists(f): print("missing", f); continue
    A = N.LashNet(pretrained=False).eval(); A.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)); r = {}
    bn = []
    for g in range(48683, 48690):
        img = rd(g); al = alpha_of(A, [rd(g - 1), img, rd(g + 1)]); c, rp = pupil(img, c0, 1.6 * r0)
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]; bn.append(float(al[np.hypot(xx - c[0], yy - c[1]) < 0.8 * rp].mean()))
        if g == 48686: figs[("BN", tag)] = (img, al, c, rp)
    r["BN_pupil_floor_alpha"] = bn
    wl, wb = [], []
    for fr in (12, 60, 120, 180, 240):
        img = V[fr].astype(np.float32); al = alpha_of(A, [V[fr - 1].astype(np.float32), img, V[fr + 1].astype(np.float32)])
        c, rp = pupil(img, (275.96, 275.76), 210); yy, xx = np.mgrid[:544, :544]; d = np.hypot(xx - c[0], yy - c[1]); ang = (np.rad2deg(np.arctan2(yy - c[1], xx - c[0]))) % 360
        sect = (ang >= 255) & (ang <= 325) & (d > 0.8 * rp) & (d < 1.7 * rp)
        th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))); thin = (th > 6).astype(np.uint8)
        lash = (thin & (1 - cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))).astype(bool) & sect
        bg = sect & (d > 1.05 * rp) & ~cv2.dilate(lash.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        wl.append(float(al[lash].mean()) if lash.sum() > 20 else float("nan")); wb.append(float(al[bg].mean()))
        if fr == 120: figs[("WT", tag)] = (img, al, c, rp, lash)
    r["WT_alpha_along_lash"] = wl; r["WT_alpha_iris_background"] = wb
    res[tag] = r; print(tag, {k: [round(x, 3) for x in v] for k, v in r.items()}, flush=True)
json.dump(res, open(IS + "LASH_SYNTH/real/realcmp.json", "w"), indent=1)
# figure: rows BN / WT, columns RAW | alpha per tag (red over raw), zoomed
tags = [t for t in a.tags.split(",") if ("BN", t) in figs]; rows = []
for key in ("BN", "WT"):
    tiles = []
    for j, t in enumerate(tags):
        img, al, c, rp = figs[(key, t)][:4]
        if key == "BN": x0, y0, x1, y1 = int(c[0] - 1.3 * rp), max(0, int(c[1] - 1.9 * rp)), int(c[0] + 1.3 * rp), int(c[1] + 0.2 * rp)
        else: x0, y0, x1, y1 = int(c[0] - 0.3 * rp), max(0, int(c[1] - 1.6 * rp)), min(544, int(c[0] + 1.5 * rp)), int(c[1] - 0.3 * rp)
        g = np.clip(img[y0:y1, x0:x1], 0, 255).astype(np.uint8); a_ = al[y0:y1, x0:x1]; b = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32)
        if j == 0: tiles.append(b.copy())
        o = b.copy(); o[..., 2] = o[..., 2] * (1 - a_) + 255 * a_; o[..., :2] *= (1 - 0.6 * a_[..., None]); tiles.append(o)
    h = min(t_.shape[0] for t_ in tiles); tiles = [cv2.resize(t_, (int(t_.shape[1] * 300 / h), 300)) for t_ in tiles]
    rows.append(np.concatenate(tiles, 1))
wmax = max(r_.shape[1] for r_ in rows); rows = [np.pad(r_, ((0, 0), (0, wmax - r_.shape[1]), (0, 0)), constant_values=255) for r_ in rows]
im = np.concatenate(rows, 0).astype(np.uint8); bar = np.full((36, im.shape[1], 3), 255, np.uint8)
cv2.putText(bar, "rows BN f531 / WT frame 120;  RAW | alpha (red): " + " | ".join(tags), (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
os.makedirs(IS + "LASH_SYNTH/real/phone", exist_ok=True); cv2.imwrite(IS + "LASH_SYNTH/real/phone/5_realcmp.png", np.concatenate([bar, im], 0)); print("figure written")
