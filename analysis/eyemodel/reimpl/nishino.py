"""Nishino & Nayar, "Eyes for Relighting" (SIGGRAPH 2004) re-implemented on BN_070622 LEFT (T8; repo .venv; my code only).

What the paper does (papers/nishino_nayar_sg04.pdf):
  Sec. 3.1 Eq. (1)-(2): ellipsoidal cornea (R 7.8 mm, e 0.5), limbus r 5.5 mm.
  Sec. 3.2 Eq. (3)-(5): self-calibration from the limbus ellipse (weak perspective).
  Sec. 3.3 Eq. (6):     every corneal pixel -> incident light direction Vi by the mirror law.
  Sec. 4:               environment map = the image values carried to their Vi directions (a spherical map).
  Sec. 5.1:             a point source direction = the direction of the brightest point of the environment map; across frames
                        a smooth (7th-order polynomial) trajectory is fitted (moving source). Accuracy test: 8 known
                        directions, RMS az 1.56 / polar 3.13 deg.
What we do:
  A. GLINT TEST (the paper's accuracy test with OUR known sources): the two goggle LEDs (geom_bn.LEDS, positions fitted once to
     the f531 glints with the scan cornea - so f531 itself is not independent; all other frames/gazes are) are recovered from
     their glints in every reopening frame with a pose: reflected ray (Eq. 6) -> miss distance to the LED (mm) and angle error
     (deg, seen from the corneal point). Four cornea models: Nishino's average ellipsoid (R 7.8, p 0.75), the validated Pentacam
     front conic (R 7.89, p 0.77), the geom_bn sphere (R 7.89, p 1), the scan's apex sphere (R 7.404, p 1).
  B. ENVIRONMENT MAP (Sec. 4) accumulated over all open-eye reopening frames (1100+ frames, many gazes): each corneal pixel
     below the lid border is mapped to the point where its reflected ray meets a goggle-fixed sphere of radius R_ENV about the
     globe centre (the shadow light is ~100-360 mm away, so the direction FROM THE GLOBE CENTRE needs the distance; R_ENV
     150 mm, also infinity); two maps: mean grey (the paper's map) and mean top-hat highlight (grey - 21 px median), which keeps
     point reflections and drops the iris texture. Frames with different gazes put a fixed source at the same env cell, the
     iris texture at different cells (it averages out).
  C. Brightest points (Sec. 5.1) of the highlight map outside the LED directions = candidate light(s); compared with the
     shadow-derived light (az -1..-9, el +8..+14 deg: BA -1.0/+8.5, fullrec train -5.6/+11.0/103 mm, -8.7/+13.4).
     The forward position of the shadow light's corneal reflection is also predicted per frame and the image is checked there.
Coordinates: picture px (full = picture + 235); az + nasal, el + up (bundle.sdir), about the globe centre, goggle frame.
usage: nishino.py glints | env | peaks"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code")
import cornea as K, geom_bn as G
from bundle import sdir, az_el
FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; OUT = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/nishino"; OFF = 235
os.makedirs(OUT, exist_ok=True)
MODELS = {"nishino_avg (R7.8 p0.75)": (7.8, 0.75), "pentacam_conic (R7.89 Q-0.23)": (7.89, 0.77), "sphere R7.89": (7.89, 1.0), "scan apex sphere R7.404": (7.404, 1.0)}
def frames_iter():
    for pf in sorted(glob.glob(f"{FR}/pose/*.json")):
        rid = os.path.basename(pf)[:-5]; P = json.load(open(pf))["frames"]
        z = np.load(f"{FR}/classified/{rid}.npz", allow_pickle=True) if os.path.exists(f"{FR}/classified/{rid}.npz") else None
        yield rid, P, z
def reflected_model(px, py, gaze, R, p, rmax=K.R_LIMBUS):
    C, d = K.pixel_rays(px, py); S, N, r, ok = K.intersect(C, d, gaze, p=p, R=R, rmax=rmax); return S, K.reflect(d, N), ok
def glint_test():
    rows = []
    for rid, P, z in frames_iter():
        for f, v in P.items():
            gl = v.get("glints_full"); T = v.get("T"); gz = v.get("gaze")
            if not gl or T is None or gz is None or len(gl) != 2: continue
            G.set_eye_translation(T); g = np.array(gl) - [OFF, 0]
            for name, (R, p) in MODELS.items():
                S, o, ok = reflected_model(g[:, 0], g[:, 1], gz, R, p)
                for i, led in ((0, "LED_temporal"), (1, "LED_nasal")):   # image-left glint = temporal LED (mirrored image, left eye)
                    if not ok[i]: continue
                    L = G.LEDS[led]; miss, t = K.ray_point_distance(S[i], o[i], L); want = (L - S[i]) / np.linalg.norm(L - S[i])
                    rows.append(dict(rid=rid, frame=int(f), src=v["src"], model=name, led=led, miss_mm=miss, ang_deg=float(np.degrees(np.arccos(np.clip(o[i] @ want, -1, 1)))), gaze=gz))
    out = {}
    for name in MODELS:
        for led in ("LED_temporal", "LED_nasal"):
            r = [x for x in rows if x["model"] == name and x["led"] == led]; a = np.array([x["ang_deg"] for x in r]); m = np.array([x["miss_mm"] for x in r])
            rl = [x for x in r if x["src"] == "limbus"]; al = np.array([x["ang_deg"] for x in rl])
            out[f"{name} | {led}"] = dict(n=len(r), ang_median=float(np.median(a)), ang_p90=float(np.percentile(a, 90)), miss_mm_median=float(np.median(m)),
                                         n_limbus_pose=len(rl), ang_median_limbus_pose=float(np.median(al)) if len(al) else None)
    json.dump(dict(summary=out, note="angle between the reflected glint ray and the direction to the known LED, seen from the corneal point; LEDs fitted at f531 (scan cornea)"), open(f"{OUT}/glint_test.json", "w"), indent=1)
    for k, v in out.items(): print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
AZ = np.arange(-90, 90.01, 0.5); EL = np.arange(-60, 60.01, 0.5)
def env(R_ENV=150.0, step=2, model="pentacam_conic (R7.89 Q-0.23)"):
    R, p = MODELS[model]; tag = "inf" if not np.isfinite(R_ENV) else f"{int(R_ENV)}"
    acc = {k: np.zeros((len(EL), len(AZ))) for k in ("grey", "hl", "n", "hl_pupil", "n_pupil", "sat", "grey_pupil")}
    nfr = 0; gazes = []
    for rid, P, z in frames_iter():
        if z is None: continue
        W = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r"); f0 = int(z["frames"][0]); border = z["border"]
        for t in range(len(z["frames"])):
            v = P.get(str(int(z["frames"][t])), {}); T = v.get("T"); gz = v.get("gaze")
            if T is None or gz is None or v.get("src") == "none": continue
            if not np.isfinite(border[t]).any(): continue
            g = np.array(W[t]).astype(np.float32); G.set_eye_translation(T)
            A, k, _ = K.frame_axes(gz); cpx = G.proj(A)[0]; rad = int(K.R_LIMBUS * 75)
            x0, x1 = int(max(cpx[0] - rad, 0)), int(min(cpx[0] + rad, 1451)); y0, y1 = int(max(cpx[1] - rad, 0)), int(min(cpx[1] + rad, 1080))
            if x1 - x0 < 50 or y1 - y0 < 50 or abs(gz[0]) > 30 or abs(gz[1]) > 30: continue
            yy, xx = np.mgrid[y0:y1:step, x0:x1:step]; xx = xx.ravel().astype(float); yy = yy.ravel().astype(float)
            bx = np.interp(xx, np.arange(1451), np.nan_to_num(border[t], nan=1e4))
            keep = yy > bx + 12
            if keep.sum() < 100: continue
            xx, yy = xx[keep], yy[keep]
            S, o, ok = reflected_model(xx, yy, gz, R, p)
            if ok.sum() < 100: continue
            S, o, xx, yy = S[ok], o[ok], xx[ok], yy[ok]
            Sg = S + G.EYE_T   # goggle frame (globe centre at T): the camera moved by -T in the eye frame, so add T back
            if np.isfinite(R_ENV):
                b = (Sg * o).sum(1); c = (Sg * Sg).sum(1) - R_ENV ** 2; tt = -b + np.sqrt(b * b - c); X = Sg + tt[:, None] * o
            else: X = o * 1e6
            a = np.degrees(np.arctan2(-X[:, 0], -X[:, 2])); e = np.degrees(np.arcsin(np.clip(X[:, 1] / np.linalg.norm(X, axis=1), -1, 1)))
            ia = np.round((a - AZ[0]) / 0.5).astype(int); ie = np.round((e - EL[0]) / 0.5).astype(int); m = (ia >= 0) & (ia < len(AZ)) & (ie >= 0) & (ie < len(EL))
            gm = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21).astype(np.float32); hl = g - gm
            gi = g[yy.astype(int), xx.astype(int)]; hi = hl[yy.astype(int), xx.astype(int)]
            pup = cv2.GaussianBlur(g, (0, 0), 4)[yy.astype(int), xx.astype(int)] < 45
            ia, ie, gi, hi, pup = ia[m], ie[m], gi[m], hi[m], pup[m]
            np.add.at(acc["grey"], (ie, ia), gi); np.add.at(acc["hl"], (ie, ia), hi); np.add.at(acc["n"], (ie, ia), 1)
            np.add.at(acc["hl_pupil"], (ie[pup], ia[pup]), hi[pup]); np.add.at(acc["grey_pupil"], (ie[pup], ia[pup]), gi[pup]); np.add.at(acc["n_pupil"], (ie[pup], ia[pup]), 1); np.add.at(acc["sat"], (ie, ia), gi > 235)
            nfr += 1; gazes.append(gz)
        print(rid, nfr, flush=True)
    np.savez_compressed(f"{OUT}/envmap_{tag}.npz", AZ=AZ, EL=EL, nframes=nfr, gazes=np.array(gazes), model=model, **acc); print("frames", nfr)
def predicted_reflections():
    """per frame: the image position where each candidate light's corneal reflection must appear + the local top-hat value there"""
    LIGHTS = {"BA all six (-1.0, +8.5, 364)": 364 * sdir(-1.0, 8.5), "fullrec train (-5.6, +11.0, 103)": 103.2 * sdir(-5.6, 11.0), "lash3d (-8.4, +14.3, 150)": 150 * sdir(-8.4, 14.3)}
    rows = []
    for rid, P, z in frames_iter():
        if z is None: continue
        W = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r")
        for t in [len(z["frames"]) - 1, len(z["frames"]) - 4]:
            v = P.get(str(int(z["frames"][t])), {}); T = v.get("T"); gz = v.get("gaze")
            if T is None or gz is None: continue
            G.set_eye_translation(T); g = np.array(W[t]).astype(np.float32); hl = g - cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21).astype(np.float32)
            for nm, L in LIGHTS.items():
                fp = K.forward_glint(L - np.array(T), gz)
                if fp is None: continue
                x, y = fp[0]; xi, yi = int(round(x)), int(round(y))
                if not (10 <= xi < 1441 and 10 <= yi < 1070): continue
                win = hl[yi - 6:yi + 7, xi - 6:xi + 7]; ring = np.r_[hl[yi - 20:yi + 21, xi - 20:xi - 12].ravel(), hl[yi - 20:yi + 21, xi + 13:xi + 21].ravel()]
                rows.append(dict(rid=rid, frame=int(z["frames"][t]), light=nm, x=float(x), y=float(y), grey=float(g[yi, xi]), hl_max=float(win.max()), ring_sd=float(np.std(ring))))
    json.dump(rows, open(f"{OUT}/predicted_reflections.json", "w"), indent=0); print(len(rows))

def lsq_point(S, o, L0):
    """source position L minimising the angle between each reflected ray o_i and the direction S_i -> L (robust soft-L1,
    started at the geom_bn LED). (A linear closest-point-to-rays solve is degenerate here: the reflected rays of one LED are
    nearly parallel, so it collapses onto the corneal caustic.)"""
    from scipy.optimize import least_squares
    def res(L):
        w = L[None] - S; w /= np.linalg.norm(w, axis=1, keepdims=True); return (o - w).ravel()
    return least_squares(res, L0, loss="soft_l1", f_scale=0.02).x
def glint_fit():
    """the two LED positions re-estimated from the glints of the TRAIN reopenings (fullrec split) by least-squares ray
    intersection, then the HELD-OUT reopenings' glints are predicted: angle error (deg, seen from the corneal point) and image
    error (px, forward reflection). Same for each cornea model. (The geom_bn LEDs were fitted once at f531 with the scan cornea
    and an older camera aim (~30 px off, geom_bn note): they leave a systematic 60 px error on the nasal glint, see glint_test.)"""
    REO = {r["id"]: r["split"] for r in json.load(open(f"{FR}/reopenings.json"))["reopenings"]}
    data = []
    for rid, P, z in frames_iter():
        for f, v in P.items():
            gl = v.get("glints_full"); T = v.get("T"); gz = v.get("gaze")
            if not gl or T is None or gz is None or len(gl) != 2 or not v["src"].startswith(("limbus", "pupil+glints")): continue
            if abs(gz[0]) > 25 or abs(gz[1]) > 25: continue
            data.append((rid, REO.get(rid, "heldout"), int(f), v["src"], np.array(T, float), gz, np.array(gl) - [OFF, 0]))
    out = {}
    for name, (R, p) in MODELS.items():
        K.R_APEX, K.P_CONIC = R, p; rays = {0: {"train": [], "heldout": []}, 1: {"train": [], "heldout": []}}
        for rid, sp, f, src, T, gz, g in data:
            G.set_eye_translation(T); S, o, ok = reflected_model(g[:, 0], g[:, 1], gz, R, p)
            for i in (0, 1):
                if ok[i]: rays[i][sp].append((S[i] + T, o[i], rid, f, T, gz, g[i]))   # goggle frame
        res = {}
        for i, led in ((0, "LED_temporal"), (1, "LED_nasal")):
            tr = rays[i]["train"]; L = lsq_point(np.array([r[0] for r in tr]), np.array([r[1] for r in tr]), G.LEDS_REF[led])
            def errs(rs):
                a = []
                for Sg, o, rid, f, T, gz, gi in rs:
                    w = L - Sg; w /= np.linalg.norm(w); a.append(np.degrees(np.arccos(np.clip(o @ w, -1, 1))))
                return np.array(a)
            at, ah = errs(tr), errs(rays[i]["heldout"]); px = []
            for Sg, o, rid, f, T, gz, gi in rays[i]["heldout"][::4]:
                G.set_eye_translation(T); fp = K.forward_glint(L - T, gz)
                if fp is not None: px.append(float(np.linalg.norm(fp[0] - gi)))
            a0, e0, r0 = az_el(L); Lg = G.LEDS_REF[led]
            res[led] = dict(L_fit_goggle_mm=np.round(L, 2).tolist(), az_el_r=[round(a0, 2), round(e0, 2), round(r0, 1)], geom_bn_LED_mm=np.round(Lg, 2).tolist(), dist_to_geom_bn_LED_mm=round(float(np.linalg.norm(L - Lg)), 2),
                            n_train=len(tr), n_heldout=len(ah), train_ang_median=round(float(np.median(at)), 2), heldout_ang_median=round(float(np.median(ah)), 2), heldout_ang_rms=round(float(np.sqrt(np.mean(ah ** 2))), 2),
                            heldout_ang_p90=round(float(np.percentile(ah, 90)), 2), heldout_px_median=round(float(np.median(px)), 1) if px else None, heldout_px_p90=round(float(np.percentile(px, 90)), 1) if px else None, n_px=len(px))
        out[name] = res; print(name, json.dumps(res), flush=True)
    K.R_APEX, K.P_CONIC = 7.89, 0.77
    json.dump(out, open(f"{OUT}/glint_fit_heldout.json", "w"), indent=1)

def spots():
    """Sec. 5.1 'brightest point' per frame, restricted to small isolated spots inside the pupil (where the iris does not
    contaminate the reflection, Sec. 4 note on iris reflections): local maxima of the top-hat > 12 grey, area <= 40 px, not the
    two saturated LED glints (+-25 px). Each spot -> reflected direction (Eq. 6) -> az/el where it meets the R_ENV sphere and at
    infinity. A goggle-fixed source gives ONE direction for all gazes; Purkinje III/IV images of the LEDs or noise do not."""
    rows = []
    for rid, P, z in frames_iter():
        if z is None: continue
        W = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r")
        for t in range(len(z["frames"])):
            v = P.get(str(int(z["frames"][t])), {}); T = v.get("T"); gz = v.get("gaze")
            if T is None or gz is None or abs(gz[0]) > 25 or abs(gz[1]) > 25: continue
            g = np.array(W[t]).astype(np.float32); G.set_eye_translation(T)
            pup = cv2.erode((cv2.GaussianBlur(g, (0, 0), 4) < 45).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            hl = g - cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21).astype(np.float32)
            m = ((hl > 12) & pup).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            gl = np.array(v.get("glints_full") or [[-1e4, -1e4]]) - [OFF, 0]
            for k in range(1, n):
                if st[k, 4] > 40: continue
                c = cen[k]
                if np.min(np.linalg.norm(gl - c, axis=1)) < 25: continue
                S, o, ok = reflected_model(np.array([c[0]]), np.array([c[1]]), gz, 7.89, 0.77)
                if not ok[0]: continue
                Sg = S[0] + G.EYE_T; b = Sg @ o[0]; cc = Sg @ Sg - 150.0 ** 2; X = Sg + (-b + np.sqrt(b * b - cc)) * o[0]
                a150, e150, _ = az_el(X); ainf, einf, _ = az_el(o[0] * 1e6)
                rows.append(dict(rid=rid, frame=int(z["frames"][t]), x=float(c[0]), y=float(c[1]), area=int(st[k, 4]), peak=float(hl[lab == k].max()), az150=a150, el150=e150, az_inf=ainf, el_inf=einf, gaze=gz))
        print(rid, len(rows), flush=True)
    json.dump(rows, open(f"{OUT}/pupil_spots.json", "w"))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "glints": glint_test()
    elif a == "env": env(float(sys.argv[2]) if len(sys.argv) > 2 else 150.0)
    elif a == "pred": predicted_reflections()
    elif a == "gfit": glint_fit()
    elif a == "spots": spots()
