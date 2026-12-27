"""fourth test of PREREG_ride_diameter.md: single raw frames of any recording. usage: grab NAME | score"""
import glob, json, sys, warnings; warnings.filterwarnings("ignore"); from px_ride_local_iter import *; import px_ride2 as R2
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests/"; RAW_ = R2.RAWD; WW = 1451
EYES = [(s, "RIGHT") for s in ("BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322", "WT_05182022")] + [(s, "LEFT") for s in ("CL_06012022", "ML_070222", "WT_05182022")]
def files(s, eye):
    B = []
    for r in json.load(open(MAN + s + ".json"))["recordings"]:
        if r["eye"] != eye or not r["blocks"]: continue
        p = r["parts"][0]["file"]; c = glob.glob(R2.CC + "".join(ch if ch.isalnum() else "_" for ch in p) + "_*.npz"); f = glob.glob(RAW_ + s + "/**/" + glob.escape(p), recursive=True)
        if c and f: B.append((len(np.load(c[0])["blink"]), f[0], c[0]))
    return max(B) if B else None
def run(tag):
    s, eye = [e for e in EYES if e[0][:9] + e[1][0] == tag or e[0].split("_")[0] + e[1][0] == tag][0]; n, f, c = files(s, eye); z = np.load(c); bl = z["blink"]; LR = float(np.nanmedian(z["limbus_R"])); LR = LR if np.isfinite(LR) else 386.; mir = eye == "RIGHT"; fp = z["pix_mean_dev"].astype(np.float32); hot = np.zeros(fp.shape, np.uint8)
    for y, x in np.r_[z["hot"].reshape(-1, 2), z["dead"].reshape(-1, 2)].astype(int): hot[y, x] = 1
    hot = cv2.dilate(hot, np.ones((3, 3), np.uint8)) > 0; cap = cv2.VideoCapture(f); O = []; pics = []; x0 = None; tot = 0; t0 = time.time()
    for g in range(n):
        if not cap.grab(): break
        if g % 45 or bl[g]: continue
        tot += 1; im = cap.retrieve()[1][:, :, 1].astype(np.float32) - fp; m = cv2.medianBlur(np.clip(im, 0, 255).astype(np.uint8), 5).astype(np.float32); im[hot] = m[hot]; im = np.clip(im, 0, 255); im = im[:, ::-1].copy() if mir else im
        if x0 is None:
            p = R2.LT.pupil(u8(np.round(im[:, 235:235 + WW])))
            x0 = 235 if p is None else int(np.clip(235 + p[0] - 725, 0, im.shape[1] - WW))
        a = im[:, x0:x0 + WW]; u = u8(np.round(a)); pu = R2.LT.pupil(u)
        if pu is None: continue
        q = detect(u, np.array(pu[:2], float), (pu[2], pu[2]), 0.); e = ellipse(q["gradient"], np.array(pu[:2], float)) if np.isfinite(q["gradient"]).sum() >= 150 else None
        if e is None: continue
        c_, ab, ph = e; q = detect(u, c_, ab, ph); r = float(np.mean(ab)); 
        try: D = R2.LT.two_lines(u, (c_[0], c_[1], r))
        except ValueError: continue          # lid finder: empty search range
        if D["border"] is None or np.isfinite(q["gradient"]).sum() < 150: continue
        b = np.polyfit(D["xs"], D["border"](D["xs"]), 2); up = np.radians(np.arange(-60, 61, 5)); gap = float(np.min(c_[1] - r * np.cos(up) - np.polyval(b, c_[0] + r * np.sin(up)))); l0 = lower(q["intensity"], c_); L = about(*local_iter(u, *l0), c_) if l0 else np.full(360, np.nan)
        O.append(dict(g=g, gap=gap / LR * 386, c=c_, R=r, gr=q["gradient"], it=q["intensity"], lo=L, lid=b))
        if len(O) % 6 == 1 and len(pics) < 400: pics.append((gap, len(O) - 1, cv2.resize(u, None, fx=.33, fy=.33, interpolation=cv2.INTER_AREA)))
    np.savez(DAT + f"local_all_{tag}.npz", O=np.array(O, object), LR=LR); print(tag, "frames read", g + 1, "looked at", tot, "kept", len(O), "gap pct", np.percentile([o["gap"] for o in O], [5, 25, 50, 75, 95]).round(0) if O else "-", "limbus R %.0f" % LR, "x0", x0, "%.0fs" % (time.time() - t0), flush=True)
    P = sorted([p for p in pics if p[0] >= 0], key=lambda p: p[0]); t = TH + np.pi / 360; S = []
    for gp, i, a in [P[int(v)] for v in np.linspace(0, len(P) - 1, 6)] if len(P) >= 6 else []:
        o = O[i]; a = cv2.cvtColor(u8((a.astype(np.float32) - 8) * 1.8), cv2.COLOR_GRAY2BGR); xs = np.arange(0, WW, 6); cv2.polylines(a, [np.int32(np.c_[xs, np.polyval(o["lid"], xs)] * .33)], False, (0, 0, 255), 1)
        for v, col in ((o["it"], (0, 200, 255)), (o["lo"], (0, 230, 0))):
            for j in np.flatnonzero(np.isfinite(v)): cv2.circle(a, (int(.33 * (o["c"][0] + v[j] * np.cos(t[j]))), int(.33 * (o["c"][1] + v[j] * np.sin(t[j])))), 1, col, -1)
        cv2.putText(a, f"{tag} gap {o['gap']:.0f}", (6, 18), 0, .55, (0, 255, 255), 1, cv2.LINE_AA); S.append(a)
    if S: cv2.imwrite(OUT + f"tmp/local_all_{tag}.png", np.hstack(S))
def score():
    ok = n = 0; out = {}
    for s, e in EYES:
        tag = s.split("_")[0] + e[0]; z_ = np.load(DAT + f"local_all_{tag}.npz", allow_pickle=True); O = z_["O"]; badR = not 330 < float(z_["LR"]) < 440; 
        for o in O:
            if badR: up = np.radians(np.arange(-60, 61, 5)); o["gap"] = float(np.min(o["c"][1] - o["R"] * np.cos(up) - np.polyval(o["lid"], o["c"][0] + o["R"] * np.sin(up))))      # no limbus: BN scale
        mc, mr = np.median([o["c"] for o in O], 0), np.median([o["R"] for o in O]); O = [o for o in O if 15 <= o["gap"] <= 250 and np.hypot(*(np.array(o["c"]) - mc)) < 350 and .45 < o["R"] / mr < 1.8]; G = np.array([o["gap"] for o in O]); lo, hi = G < 60, G > 80
        if min(lo.sum(), hi.sum()) < 10: print("%-4s low %d open %d: no data" % (tag, lo.sum(), hi.sum())); continue
        g = np.array([dia(o["gr"], 1) for o in O]); r = []
        for k in ("it", "lo"): d = np.array([dia(o[k], 1) for o in O]) - g; r.append((np.nanmean(d[lo]) - np.nanmean(d[hi]), np.nanstd(d), np.isnan(d).mean(), np.nanmedian(d[lo]) - np.nanmedian(d[hi])))
        ll = float(np.isnan([dia(o["lo"], 1) for o in np.array(O, object)[lo]]).mean()); p = ll <= .3 and (abs(r[1][0]) < .5 or abs(r[1][0]) < .5 * abs(r[0][0])); n += 1; ok += p; out[tag] = dict(low=int(lo.sum()), open=int(hi.sum()), fixed=[float(v) for v in r[0]], local=[float(v) for v in r[1]], ok=bool(p)); print("%-4s low %4d open %4d | fixed level D %+.2f (median %+.2f) spread %.2f | local D %+.2f (median %+.2f) spread %.2f lost %.0f%% (low lid %.0f%%) | %s" % (tag, lo.sum(), hi.sum(), r[0][0], r[0][3], r[0][1], r[1][0], r[1][3], r[1][1], 100 * r[1][2], 100 * ll, "pass" if p else "FAIL"))
    print("passed", ok, "of", n); json.dump(out, open(OUT + "local_all.json", "w"), indent=1)
if __name__ == "__main__": run(sys.argv[2]) if sys.argv[1] == "grab" else score()
