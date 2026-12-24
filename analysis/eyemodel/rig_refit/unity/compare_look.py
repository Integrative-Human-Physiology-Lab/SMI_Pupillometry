"""Look check (UNITY_HELP/look_fixes.md): real BN f531 (mirrored to the unflipped VirtualCam frame) vs Unity BEFORE / AFTER, the same
measurements on all three:
  pupil floor   : grey p5/50/95 in the same two pupil boxes;
  limbus        : horizontal-sector radial profile about the limbus centre (10-90 % width, darkest value just inside the edge);
  glints        : saturated-core (>= 250) size and h/w of T and N (glintdet components);
  faint spots   : white top-hat (15 px disc) peak within 5 px of each target (P2_T, P2_N, P4_N, S core, S tail, N2; Unity targets from
                  look_fix_input.json, real targets = the measured positions mirrored), and the raw grey there.
Usage: python compare_look.py <before.png> <after.png> <out dir>   -> LOOK_SIDE_BY_SIDE.png, LOOK_CHECK.json"""
import sys, json, numpy as np, cv2
REAL = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/real_f531_picture.png"; LC = np.array([896.85, 528.59])
INP = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/look_fix_input.json"))
RIN = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json")); OBS = {k: np.array(v) for k, v in RIN["observed_unity_px"].items()}
# real spot positions (picture px, measured in f531 / HOT_MIRROR) -> unity x = 1450 - x
REAL_SPOTS = {"P2_T": (335.2, 546.5), "P2_N": (737.2, 523.4), "P4_N": (395.9, 526.4), "S core": (792.3, 548.0), "S tail": (803.5, 562.5), "N2": (835.5, 519.4)}
def tophat(g): return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
def spot(g, th, xy, r=5):
    x, y = int(round(xy[0])), int(round(xy[1])); w = th[y - r:y + r + 1, x - r:x + r + 1]; iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    return dict(tophat=round(float(w.max()), 1), raw=round(float(g[y - r + iy, x - r + ix]), 1), at=[int(x - r + ix), int(y - r + iy)])
def core(g, xy, win=45):
    x, y = int(round(xy[0])), int(round(xy[1])); w = g[y - win:y + win + 1, x - win:x + win + 1]
    n, lab, st, cen = cv2.connectedComponentsWithStats((w >= 250).astype(np.uint8), 8)
    if n < 2: return dict(area=0)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); yy, xx = np.nonzero(lab == k); C = np.cov(np.c_[xx, yy].T)
    return dict(area=int(len(xx)), w=round(4 * np.sqrt(C[0, 0]), 1), h=round(4 * np.sqrt(C[1, 1]), 1), h_over_w=round(float(np.sqrt(C[1, 1] / C[0, 0])), 3))
def limbus(g):
    out = {}; rr = np.arange(340, 450, 1.0)
    for side, a0 in (("nasal (image left)", 180.0), ("temporal (image right)", 0.0)):
        v = []
        for r in rr:
            a = np.radians(a0 + np.linspace(-30, 30, 61)); x = (LC[0] + r * np.cos(a)).astype(np.float32); y = (LC[1] + r * np.sin(a)).astype(np.float32)
            v.append(float(np.median(cv2.remap(g, x[None], y[None], cv2.INTER_LINEAR))))
        v = np.array(v); lo = np.median(v[(rr >= 350) & (rr <= 372)]); hi = np.median(v[rr >= 425]); f = (v - lo) / (hi - lo)
        i10, i90 = np.argmax(f > 0.1), np.argmax(f > 0.9); r50 = float(rr[np.argmax(f > 0.5)])
        out[side] = dict(iris=round(float(lo), 1), sclera=round(float(hi), 1), r50_px=r50, w10_90_px=float(rr[i90] - rr[i10]), dip_below_iris=round(float(lo - v[(rr > r50 - 25) & (rr < r50)].min()), 1), profile=v.round(1).tolist())
    return out
def measure(g, real):
    th = tophat(g); m = dict(pupil_centre=np.percentile(g[560:640, 820:1000], [5, 50, 95]).round(1).tolist(), pupil_upper=np.percentile(g[420:480, 850:1000], [5, 50, 95]).round(1).tolist())
    m["limbus"] = limbus(g); m["T"] = core(g, OBS["T"]); m["N"] = core(g, OBS["N"]); m["spots"] = {}
    for s in INP["sources"]:
        if s["kind"] in ("purkinje", "measured"):
            xy = (1450 - REAL_SPOTS[s["name"]][0], REAL_SPOTS[s["name"]][1]) if real and s["name"] in REAL_SPOTS else s["target_unity_px"]
            if xy is None: continue
            m["spots"][s["name"]] = spot(g, th, xy)
    return m
if __name__ == "__main__":
    bf, af, od = sys.argv[1:4]
    real = cv2.flip(cv2.imread(REAL, 0), 1).astype(np.float32); B = cv2.imread(bf, 0).astype(np.float32); A = cv2.imread(af, 0).astype(np.float32)
    R = {"real (mirrored)": measure(real, True), "unity before": measure(B, False), "unity after": measure(A, False)}
    json.dump(R, open(od + "/LOOK_CHECK.json", "w"), indent=1)
    for k, v in R.items():
        print("==", k, "| pupil", v["pupil_centre"], v["pupil_upper"], "| T", v["T"], "| N", v["N"])
        for s, q in v["limbus"].items(): print("   limbus", s, {kk: q[kk] for kk in q if kk != "profile"})
        print("   spots", {s: (q["tophat"], q["raw"]) for s, q in v["spots"].items()})
    # picture: rows = real | before | after; columns = full crop, N zoom, T zoom, limbus zoom (unmarked, true pixels x3)
    ims = [("REAL BN f531 (mirrored)", real), ("UNITY before", B), ("UNITY after", A)]
    def lab(im, t):
        im = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1); cv2.putText(im, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return im
    def z(im, c, h=40, s=3): x, y = int(c[0]), int(c[1]); return cv2.resize(im[y - h:y + h, x - h:x + h], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    rows = []
    for t, im in ims:
        full = cv2.resize(im[300:760, 450:1350], None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
        zN = z(im, OBS["N"] + [-15, 12]); zT = z(im, OBS["T"]); zL = z(im, (LC[0] - 395, LC[1]))
        zz = np.hstack([zN, zT, zL]); zz = cv2.resize(zz, (int(zz.shape[1] * full.shape[0] / zz.shape[0]), full.shape[0]), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([lab(full, t), lab(zz, "zoom x%.1f: N + faint spots | T | nasal limbus" % (3 * full.shape[0] / 240))]))
    Wd = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, Wd - r.shape[1]), (0, 0))) for r in rows]
    leg = np.zeros((110, Wd, 3), np.uint8); v = R
    lines = ["pupil floor median (centre box): real %.0f | before %.0f | after %.0f grey" % (v["real (mirrored)"]["pupil_centre"][1], v["unity before"]["pupil_centre"][1], v["unity after"]["pupil_centre"][1]),
             "T glint h/w (saturated core): real %.2f | before %.2f | after %.2f;   N: real %.2f | before %.2f | after %.2f" % tuple(v[k][g].get("h_over_w", np.nan) for g in "TN" for k in ("real (mirrored)", "unity before", "unity after")),
             "limbus nasal 10-90 width px: real %.0f | before %.0f | after %.0f;  dark dip below iris: real %.0f | before %.0f | after %.0f" % tuple(v[k]["limbus"]["nasal (image left)"][q] for q in ("w10_90_px", "dip_below_iris") for k in ("real (mirrored)", "unity before", "unity after")),
             "faint spots top-hat real/after: " + "  ".join("%s %.0f/%.0f" % (s, v["real (mirrored)"]["spots"].get(s, {}).get("tophat", np.nan), v["unity after"]["spots"].get(s, {}).get("tophat", np.nan)) for s in REAL_SPOTS)]
    for i, t in enumerate(lines): cv2.putText(leg, t, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(od + "/LOOK_SIDE_BY_SIDE.png", np.vstack(rows + [leg]))
