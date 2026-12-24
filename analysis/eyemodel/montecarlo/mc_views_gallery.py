"""F_views_gallery: a visual inventory of the VIEW TYPES in BN_070622 LEFT's hour (73499 frames), with raw crops of the lash band, frame
counts, what each type can constrain, the pose available, and which views the Monte Carlo runs used. CPU only.
Per-frame signals (no new video decoding): closure agent lid_phi.npy (lid elevation, deg), lid_over_pupil.npz (closed / pupil truncated by
the lid / valid), closures.json (long closures, partial closures), lid_flow.npz (sharp frames around long closures); fullrec frames.npz
(pupil position and area). Example crops come from frames already decoded at full resolution: fullrec windows/ (62 reopenings, spread over
the hour) and closure windows C1 (7:21 long closure), C2 (17:14 closures). BN_071622 is a different person: excluded.
usage: mc_views_gallery.py"""
import os, json, numpy as np, cv2
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT = LM + "montecarlo/REVIEW/"; os.makedirs(OUT, exist_ok=True)
N = 73499; FPS = 30.0
phi = np.load(LM + "closure/lid_phi.npy"); lop = np.load(LM + "closure/lid_over_pupil.npz"); valid = lop["valid"].astype(bool); closed = lop["closed"].astype(bool); trunc = lop["trunc"].astype(bool)
fr = np.load(LM + "fullrec/frames.npz"); pup = fr["pupil_full"]; parea = fr["pupil_area_q4"]
CJ = json.load(open(LM + "closure/closures.json")); LF = np.load(LM + "closure/lid_flow.npz")
sp = np.full(N, np.nan); d = np.abs(np.diff(phi)); sp[1:-1] = np.fmax(d[:-1], d[1:])                       # deg / frame (max of both sides)
in_long = np.zeros(N, bool)
for e in CJ["closures_over_1s"]: in_long[e["start"]:e["end"] + 1] = True
in_part = np.zeros(N, bool)
for e in CJ["partial_closures_over_0p5s"]: in_part[e["start"]:e["end"] + 1] = True
creep = np.zeros(N, bool)
for k in LF.files:
    if k.endswith("_sharp"):
        c = k[:-6]; f = LF[c + "_frames"]; sh = LF[c + "_sharp"].astype(bool); ang = LF[c + "_angle"]; rest = np.nanpercentile(ang, 5)
        creep[f[sh & (ang > rest + 2) & (ang < rest + 12)]] = True
open_lvl = np.nanpercentile(phi[valid & ~closed], 50)
cat = {
 "open, steady": valid & ~closed & ~trunc & (sp < 0.5),
 "fast motion (blink / reopening, >= 3.5 deg/frame, blurred)": valid & (sp >= 3.5),
 "moving lid, sharp-ish (0.5-3.5 deg/frame: parallax, shadows sweeping)": valid & ~closed & (sp >= 0.5) & (sp < 3.5),
 "half-open, lid over the pupil, steady (lashes over the dark pupil)": valid & trunc & ~closed & (sp < 0.5),
 "slow partial closures (events > 0.5 s)": valid & in_part,
 "long closures, closed (events > 1 s)": valid & closed & in_long,
 "closure creep (sharp, 2-12 deg above the closed rest)": valid & creep,
}
counts = {k: int(v.sum()) for k, v in cat.items()}
ow = cat["open, steady"]
gx = pup[:, 0]; gy = pup[:, 1]; qa = np.nanpercentile(parea[ow], [33, 67]); qphi = np.nanpercentile(phi[ow], [5, 50, 95])
sub = dict(gaze_x_terciles=np.nanpercentile(gx[ow], [33, 67]).round(0).tolist(), gaze_y_terciles=np.nanpercentile(gy[ow], [33, 67]).round(0).tolist(),
           pupil_area_terciles_q4=qa.round(0).tolist(), lid_elevation_open_p5_p50_p95_deg=qphi.round(1).tolist(),
           n_long_closures=len(CJ["closures_over_1s"]), n_partial_closures=len(CJ["partial_closures_over_0p5s"]), n_all_closure_events=CJ["n_closures"])
# ------------------------------------------------------------------ examples from full-res windows
W = {}; RO = {r["id"]: r for r in json.load(open(LM + "fullrec/reopenings.json"))["reopenings"]}
for f in sorted(os.listdir(LM + "fullrec/windows")):
    rid = f[:-4]; A = np.load(LM + f"fullrec/windows/{f}", mmap_mode="r")
    if rid not in RO: continue
    W[rid] = (A, np.arange(RO[rid]["window"][0], RO[rid]["window"][0] + A.shape[0]))
for c in ("C1", "C2"):
    W[c] = (np.load(LM + f"closure/windows/{c}.npy", mmap_mode="r"), np.load(LM + f"closure/windows/{c}_frames.npy").astype(int))
where = {}
for key, (A, fr_) in W.items():
    for i, g in enumerate(fr_): where.setdefault(int(g), (key, i))
avail = np.zeros(N, bool); avail[list(where)] = True
def pick(mask, n=3, order=None, q=(0.0, 0.5, 1.0)):
    g = np.where(mask & avail)[0]
    if not len(g): return []
    if order is not None:
        g = g[np.argsort(order[g])]; return [int(g[int(round(x * (len(g) - 1)))]) for x in q][:n]
    return [int(x) for x in g[np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int)]]
ex = {
 "open, steady: GAZE (pupil x low / mid / high)": pick(ow, order=gx),
 "open, steady: PUPIL SIZE (small / mid / large)": pick(ow, order=parea),
 "open, steady: LID APERTURE (lid 5th / 50th / 95th percentile; lid signal valid -10..30 deg)": pick(ow & (phi > -10) & (phi < 30), order=phi, q=(0.05, 0.5, 0.95)),
 "fast motion (blink / reopening, >= 3.5 deg/frame, blurred)": pick(cat["fast motion (blink / reopening, >= 3.5 deg/frame, blurred)"]),
 "moving lid, sharp-ish (0.5-3.5 deg/frame: parallax, shadows sweeping)": pick(cat["moving lid, sharp-ish (0.5-3.5 deg/frame: parallax, shadows sweeping)"]),
 "half-open, lid over the pupil, steady (lashes over the dark pupil)": pick(cat["half-open, lid over the pupil, steady (lashes over the dark pupil)"] & (phi > -10), order=phi, q=(0.0, 0.05, 0.15)),
 "slow partial closures (events > 0.5 s)": pick(cat["slow partial closures (events > 0.5 s)"]),
 "long closures, closed (events > 1 s)": pick(cat["long closures, closed (events > 1 s)"]),
 "closure creep (sharp, 2-12 deg above the closed rest)": pick(cat["closure creep (sharp, 2-12 deg above the closed rest)"]),
}
B4 = np.load(LM + "closure/closure_frames.npz")["border_q4"] * 4
TW, TH = 726, 190
def crop(g):
    """the LASH BAND of that frame: rows border - 120 .. + 260 full px around its measured lid border (closure agent cl1),
    whole width, half size"""
    key, i = where[g]; im = np.array(W[key][0][i]); b = float(B4[g]) if np.isfinite(B4[g]) else 300.0
    y0 = int(np.clip(b - 120, 0, im.shape[0] - 380))      # the border = the TOP of the lash band when open, the lash line when closed
    return cv2.resize(im[y0:y0 + 380], (TW, TH), interpolation=cv2.INTER_AREA), key
rows = []
for name, gs in ex.items():
    tiles = []
    for g in gs:
        im, key = crop(g); strip = np.zeros((26, TW, 3), np.uint8)
        cv2.putText(strip, f"frame {g} ({g / FPS / 60:.1f} min), lid {phi[g]:.0f} deg, speed {sp[g]:.1f} deg/frame", (4, 18), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([strip, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)]))
    while len(tiles) < 3: tiles.append(np.zeros((TH + 26, TW, 3), np.uint8))
    head = np.zeros((32, 3 * TW, 3), np.uint8); base = name.split(":")[0]
    cnt = counts.get(base, counts.get("open, steady")) if base.startswith("open") else counts.get(name, 0)
    cv2.putText(head, f"{name}  |  {cnt} frames in the hour ({cnt / FPS / 60:.1f} min)", (6, 22), 0, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    rows.append(np.vstack([head, np.hstack(tiles)]))
title = np.zeros((40, 3 * TW, 3), np.uint8); cv2.putText(title, "F: VIEW TYPES in BN_070622 LEFT (73499 frames, 41 min) - RAW lash band (rows lid border - 120 .. + 260 full px, full width, half size); nothing drawn", (6, 26), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(OUT + "F_views_gallery.png", np.vstack([title] + rows))
json.dump(dict(counts=counts, sub=sub, examples=ex, n_valid=int(valid.sum()), n_frames=N), open(OUT + "F_views_counts.json", "w"), indent=1)
print(json.dumps(dict(counts=counts, sub=sub), indent=1)); print({k: v for k, v in ex.items()})
