"""lid-riding layer for ANY left-eye recording: limbus from the calibration pass, lid line from the two-line detector. usage: grab REC | prep REC | port   (REC = BN_071622L ; port = BN_070622 with this front end)"""
import json, warnings; warnings.filterwarnings("ignore", category=RuntimeWarning); from px_ride import *
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py"); import lid_two_lines as LT
OFFX = DA.OFF; RAWD = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"; CC = AN + "/_cache/calib_"
RECS = dict(BN_071622L=dict(files=[RAWD + "BN_071622/BN_071622_V0215_20780217_122251.mp4", RAWD + "BN_071622/BN_071622_V0215_20780217_122251_1.mp4"], cal=[CC + "BN_071622_V0215_20780217_122251_mp4_49380.npz", CC + "BN_071622_V0215_20780217_122251_1_mp4_24589.npz"]),
            port=dict(cal=[DA.CAL[0], DA.CAL[1]]))
def _more():
    """the other people's main LEFT recordings (PREREG_ride_diameter.md)"""
    import glob
    M = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests/"
    for n in ("CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322"):
        R = [r for r in json.load(open(M + n + ".json"))["recordings"] if r["eye"] == "LEFT" and r["blocks"]][0]; F, C_ = [], []
        for p in R["parts"]:
            c = glob.glob(CC + "".join(ch if ch.isalnum() else "_" for ch in p["file"]) + "_*.npz"); f = glob.glob(RAWD + n + "/**/" + glob.escape(p["file"]), recursive=True)
            if not c or not f: break
            F.append(f[0]); C_.append(c[0])
        RECS[n[:2] + "L"] = dict(files=F, cal=C_)
_more()
def cal(rec):
    C = [np.load(f) for f in RECS[rec]["cal"]]; c = {k: np.concatenate([z[k] for z in C]) for k in ("blink", "limbus_x", "limbus_y", "limbus_R")}; c["n"] = [len(z["blink"]) for z in C]; c["fpn"] = [z["pix_mean_dev"].astype(np.float32)[:, OFFX:OFFX + W] for z in C]; c["bad"] = []
    for z in C:
        b = np.zeros((H, W), np.uint8)
        for y, x in np.r_[z["hot"], z["dead"]]:
            if OFFX <= x < OFFX + W: b[y, x - OFFX] = 1
        c["bad"].append(cv2.dilate(b, np.ones((3, 3), np.uint8)) > 0)
    return c
def grab(rec):
    from px_grab import q8
    c = cal(rec); ok = (c["blink"] == 0) & np.isfinite(c["limbus_x"]); n = len(ok); S = np.array([g for g in range(0, n, 12) if ok[g]]); mm = np.memmap(DAT + f"ride_hour_{rec}.dat", np.uint16, "w+", shape=(len(S), H, W)); nm = np.zeros(len(S), int); want = set(S.tolist()); buf = {}; f = 0; j = 0; t0 = time.time()
    for part, p in enumerate(RECS[rec]["files"]):
        cap = cv2.VideoCapture(p); k = 0
        while cap.grab():
            if k < c["n"][part] and ok[f] and (round(f / 12) * 12) in want:
                im = cap.retrieve()[1][:, OFFX:OFFX + W, 1].astype(np.float32) - c["fpn"][part]; m = cv2.medianBlur(np.clip(im, 0, 255).astype(np.uint8), 5).astype(np.float32); b = c["bad"][part]; im[b] = m[b]; buf[f] = np.clip(im, 0, 255)
            f += 1; k += 1
            while j < len(S) and f > S[j] + 6:
                r = buf.get(S[j])
                if r is not None:
                    q = q8(r); L = [x for g, x in buf.items() if abs(g - S[j]) <= 6 and (g == S[j] or np.abs(q8(x) - q).mean() < 2.)]; mm[j] = (np.mean(L, 0) * 128).astype(np.uint16); nm[j] = len(L)
                j += 1; lo = S[j] - 6 if j < len(S) else 1 << 30; [buf.pop(g) for g in list(buf) if g < lo]
                if j % 300 == 0: print(j, len(S), "%.0fs" % (time.time() - t0), flush=True)
        cap.release(); print("part", part, "frames", k, "expected", c["n"][part], flush=True); f = sum(c["n"][:part + 1])
    mm.flush(); np.savez(DAT + f"ride_meta_{rec}.npz", g=S, n_mean=nm); print("done %.0fs" % (time.time() - t0), "n_mean pct", np.percentile(nm, [5, 50, 95]))
def sample2(im, l):
    lx, ly, LR = l; u = u8(np.round(im)); pu = LT.pupil(u)
    if pu is None: return None
    c, r = np.array(pu[:2], float), float(pu[2])
    if np.hypot(c[0] - lx, c[1] - ly) > .4 * LR: return None
    s = detect(u, c, (r, r), 0.)
    if np.isfinite(s["gradient"]).sum() < 150: return None
    e = ellipse(s["gradient"], c)
    if e is None: return None
    (cx, cy), ab, a = e; s = detect(u, (cx, cy), ab, a); R = np.mean(ab); D = LT.two_lines(u, (cx, cy, R))
    if D["border"] is None: return None
    b = np.polyfit(D["xs"], D["border"](D["xs"]), 2); lid = np.polyval(b, np.arange(W)); up = np.arange(-60, 61, 5); gap = float(np.min(cy - R * np.cos(np.radians(up)) - np.interp(cx + R * np.sin(np.radians(up)), np.arange(W), lid)))
    g3 = cv2.GaussianBlur(im, (0, 0), 1.2); bh = cv2.morphologyEx(u8(g3), cv2.MORPH_BLACKHAT, np.ones((1, 19), np.uint8)); th = cv2.morphologyEx(u8(g3), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)); bad = cv2.dilate(((bh > 8) | (th > 18)).astype(np.uint8), np.ones((7, 7), np.uint8)) | glare(u); G_, m = nconv(np.log(lum(im)).astype(np.float32), (~(bad > 0)).astype(np.float32), 3.)
    d0 = np.array([cx - lx, cy - ly]); w = np.stack([np.cos(TI), np.sin(TI)], 1); bb = w @ d0; RL = -bb + np.sqrt(bb ** 2 - d0 @ d0 + LR ** 2); rr = R + OFF[None] * ((RL - R) / 110)[:, None]; ix, iy = cx + rr * w[:, :1], cy + rr * w[:, 1:]; sx, sy = lx + SP_[:, 0], ly + SP_[:, 1]; dist = np.hypot(SP_[:, 0], SP_[:, 1]) - LR
    X, Y = np.r_[ix.ravel(), sx], np.r_[iy.ravel(), sy]; v = sm(G_, X, Y); q = sm(m, X, Y, 0); d = Y - np.interp(X, np.arange(W), lid); ok = (q > .5) & (d > 6) & np.isfinite(v) & (Y < H - 10) & (X > 5) & (X < W - 5) & np.r_[np.ones(ix.size, bool), dist > 22]; pin = np.hypot(np.arange(W)[None] - cx, np.arange(H)[:, None] - cy) < R - 25
    return dict(c=(cx, cy), ab=ab, ang=a, R=R, gap=gap, lid=lid[::4].astype(np.float32), rg=s["gradient"], ri=s["intensity"], v=v.astype(np.float32), ok=ok, X=X.astype(np.float32), Y=Y.astype(np.float32), d=d.astype(np.float32), ox=lx, hgt=ly - np.polyval(b, lx), inner=np.array([np.median(im[pin & (np.arange(H)[:, None] < cy - .4 * R)]), np.median(im[pin & (np.arange(H)[:, None] > cy + .4 * R)])]))
def _job(j): im = np.asarray(np.memmap(j[0], np.uint16, "r").reshape(-1, H, W)[j[1]]).astype(np.float32) / 128; return sample2(im, j[2])
def prep2(rec):
    from multiprocessing import Pool
    c = cal(rec); m = np.load(DAT + ("hour_meta.npz" if rec == "port" else f"ride_meta_{rec}.npz")); g = m["g"]; ok = (m["n_mean"] >= 4) & (c["blink"][g] == 0) & np.isfinite(c["limbus_x"][g]); ok &= (g // 9000 % 2 == 0) if rec == "port" else True; I = np.where(ok)[0]; l = np.c_[c["limbus_x"][g] - OFFX, c["limbus_y"][g], c["limbus_R"][g]]; f = DAT + ("hour.dat" if rec == "port" else f"ride_hour_{rec}.dat"); t0 = time.time()
    with Pool(2) as p: S = p.map(_job, [(f, int(i), l[i]) for i in I], chunksize=20)
    k = [j for j, s in enumerate(S) if s is not None]; I = I[k]; S = [S[j] for j in k]; h = np.array([s["hgt"] for s in S]); gg = g[I]; bad = np.zeros(len(I), bool)
    for j in range(len(I)):
        nb = [q for q in range(max(0, j - 2), min(len(I), j + 3)) if q != j and abs(gg[q] - gg[j]) < 60]; bad[j] = len(nb) >= 2 and abs(h[j] - np.median(h[nb])) > 35
    k = np.where(~bad)[0]; I = I[k]; S = [S[j] for j in k]; h = h[k]; P = np.c_[(l[I, 0] - np.median(l[I, 0])) / 14, (l[I, 1] - np.median(l[I, 1])) / 14, np.zeros(len(I)), np.zeros(len(I))]
    if rec == "port":
        o = np.load(DAT + "ride_prep.npz"); d = dict(zip(o["i"], range(len(o["i"])))); q = [(j, d[i]) for j, i in enumerate(I) if i in d]; A = np.array(q); x, y = h[A[:, 0]], o["a"][A[:, 1]]; w = np.ones(len(x), bool)
        for _ in range(5): p = np.polyfit(x[w], y[w], 1); w = np.abs(y - np.polyval(p, x)) < 2.5
        dg = np.array([S[a]["gap"] for a, _ in q]) - o["gap"][A[:, 1]]; json.dump(dict(p=p.tolist()), open(DAT + "ride_height_map.json", "w")); print("height map", p, "kept %.2f" % w.mean(), "| two-line minus my lid gap px: median %.1f, 5-95 %% %s, |d| > 20 px in %.1f %%" % (np.median(dg), np.percentile(dg, [5, 95]).round(0), 100 * (np.abs(dg) > 20).mean()))
    a = np.polyval(json.load(open(DAT + "ride_height_map.json"))["p"], h); np.savez(DAT + f"ride_prep_{rec}.npz", i=I, g=g[I], a=a, P=P, LR=l[I, 2], **{n: np.array([s[n] for s in S]) for n in S[0]}); print(rec, "samples", len(I), "dropped by the lid check", int(bad.sum()), "R", np.median([s["R"] for s in S]).round(0), "limbus R", np.median(l[I, 2]).round(0), "gap pct", np.percentile([s["gap"] for s in S], [1, 5, 25, 50, 75, 95]).round(0), "%.0fs" % (time.time() - t0))
def blur_of(rec):
    """edge blur by angle (light domain) from samples outside the scored stretches"""
    os.environ["REC"] = rec; import px_ride_fit as F; from scipy.special import erf; from scipy.optimize import least_squares; Z, st = F.load(); used = set(int(k) for s in st for k in s); k = [j for j in range(len(Z["g"])) if j not in used]; k = k[::max(1, len(k) // 40)][:40]; o = np.arange(-20, 21, .5); t = TH + np.pi / 360; deg = np.arange(15, 360, 30.); V = np.full((len(k), 12), np.nan)
    for a, j in enumerate(k):
        L = lum(F.pic_of(Z, j)); r = Z["rg"][j]; c = Z["c"][j]
        for b in range(12):
            q = [x for x in range(30 * b, 30 * b + 30) if np.isfinite(r[x])]
            if len(q) < 15: continue
            X = c[0] + (r[q][:, None] + o) * np.cos(t[q])[:, None]; Y = c[1] + (r[q][:, None] + o) * np.sin(t[q])[:, None]; p = np.median(sm(L, X, Y).reshape(X.shape), 0); p = p / max(p[-1], 1e-6); s = least_squares(lambda z: z[0] + (z[1] + z[4] * o) * (1 + erf((o - z[2]) / abs(z[3]) / 2 ** .5)) / 2 - p, [p[0], 1, 0, 2, 0]); V[a, b] = abs(s.x[3]) if np.sqrt((s.fun ** 2).mean()) < .06 and abs(s.x[2]) < 6 else np.nan
    sg = np.nanmedian(V, 0); sg = np.where(np.isfinite(sg), sg, np.nanmedian(sg)); json.dump(dict(deg=deg.tolist(), sigma=np.clip(sg, .8, 6).tolist(), samples=len(k), g=[int(Z["g"][j]) for j in k]), open(DAT + f"ride_sigma_{rec}.json", "w")); print("edge blur px", dict(zip(deg.astype(int).tolist(), sg.round(2).tolist())), "from", len(k), "samples outside the stretches")
def sheet(rec):
    Z = np.load(DAT + f"ride_prep_{rec}.npz"); import px_ride_fit as F; f = DAT + ("hour.dat" if rec == "port" else f"ride_hour_{rec}.dat"); mm = np.memmap(f, np.uint16, "r").reshape(-1, H, W); o = np.argsort(Z["gap"])[np.linspace(0, len(Z["g"]) - 1, 12).astype(int)]; out = []
    for k in o: a = cv2.cvtColor(u8((mm[Z["i"][k]] / 128. - 10) * 1.6), cv2.COLOR_GRAY2BGR); line(a, np.arange(0, W, 4), Z["lid"][k], 0, 0, 1, (0, 0, 255), 3); t = TH + np.pi / 360; line(a, Z["c"][k][0] + Z["rg"][k] * np.cos(t), Z["c"][k][1] + Z["rg"][k] * np.sin(t), 0, 0, 1, (0, 255, 0), 3); out.append(text(cv2.resize(a, None, fx=.33, fy=.33, interpolation=cv2.INTER_AREA)[:250], f"g{Z['g'][k]} gap {Z['gap'][k]:.0f} a {Z['a'][k]:.1f}"))
    cv2.imwrite(OUT + f"tmp/ride_sheet_{rec}.png", vst([hst(out[i:i + 4]) for i in range(0, 12, 4)]))
if __name__ == "__main__": {"grab": grab, "prep": prep2, "blur": blur_of, "sheet": sheet}[sys.argv[1]](sys.argv[2])
