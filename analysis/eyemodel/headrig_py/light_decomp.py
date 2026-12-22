"""Feynman light decomposition (2026-12-22): path-traced f305 with ptBounces 1 (DIRECT light only: camera ray -> surface -> LED)
and ptBounces 4 (FULL); INDIRECT = full - direct (linear luminance .f32; light adds linearly). Region ratios (picture px, 1451x1080,
the frame's measured border; pupil centre/radius = the dark blob of the full 8-bit shot):
  lid/sclera : lid skin just above the border (d = -40..-15 px) / sclera plateau (d = 60..100), on image-right columns whose
               window lies on pure sclera (>= limbus R 406 + 40 px from the pupil centre)
  iris top/bottom : mean of the grey 30 px outside the pupil edge at 60-120 deg (visible, below the border + 5) / 240-300 deg
  band/mirror : iris just under the border (d 0..15) / the mirror point through the pupil centre (lower iris), columns |x-cx| < 0.8 r
  scleral window : sclera d 0..40 under the border / its plateau d 60..100 (pure-sclera columns)
For each: real (8-bit), model full in the same 8-bit encoding (one exposure gain: median lower-iris grey = real), and model
LINEAR full / direct / indirect, plus the indirect share of each region. usage: light_decomp.py b1_job b4_job input.json frame out.json"""
import sys, json, numpy as np, cv2
j1, j4, ij, F0, outp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
J = json.load(open(ij)); fr = [f for f in J["frames"] if f["frame"] == F0][0]; W, H = J["width"], J["height"]; B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
def lin(jd, shot="full"): a = np.fromfile(f"{jd}/seed00/f{F0:05d}_{shot}.f32", np.float32).reshape(H, W); return cv2.resize(a[::-1, ::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
def real():
    z = np.load(f"{B}/frames/f{F0:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), np.nan, np.float32); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def srgb(x): x = np.clip(x, 0, 1); return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
xs, ys = np.array(fr["lidX"]), np.array(fr["lidY"]); bord = lambda x: np.interp(x, xs, ys)
R0 = real(); g8 = np.nan_to_num(R0, nan=128).astype(np.uint8)
m = (cv2.GaussianBlur(g8, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); (cx, cy), r = cen[k], np.sqrt(st[k, 4] / np.pi)
def regions():
    Rg = {}
    cols = [x for x in range(int(cx + 300), min(int(cx + 701), 1449), 3) if not np.any(np.hypot(x - cx, bord(x) + np.arange(0, 101) - cy) < 446) and bord(x) + 100 < 1078]
    def band(d0, d1, cl): return [(int(bord(x) + d), x) for x in cl for d in range(d0, d1 + 1, 2)]
    Rg["lid"] = band(-40, -15, cols); Rg["sclera_plateau"] = band(60, 100, cols); Rg["sclera_under"] = band(0, 40, cols)
    def ring(a0, a1, vis):
        P = []
        for a in np.arange(a0, a1 + 1, 3):
            t = np.radians(a); x, y = cx + (r + 30) * np.cos(t), cy - (r + 30) * np.sin(t)
            if not vis or y > bord(x) + 5: P.append((int(y), int(x)))
        return P
    Rg["iris_top"] = ring(60, 120, True); Rg["iris_bot"] = ring(240, 300, False)
    U, Mi = [], []
    for x in range(int(cx - 0.8 * r), int(cx + 0.8 * r), 3):
        for d in range(0, 16, 2):
            y = bord(x) + d; ym = 2 * cy - y
            if np.hypot(x - cx, y - cy) > r + 8 and ym < 1078: U.append((int(y), x)); Mi.append((int(ym), x))
    Rg["under_border"] = U; Rg["under_mirror"] = Mi
    return Rg, len(cols)
Rg, ncols = regions()
def mean(img, key): P = Rg[key]; v = np.array([img[y, x] for y, x in P], float); return float(np.nanmean(v)) if len(v) else float("nan")
RAT = {"lid/sclera": ("lid", "sclera_plateau"), "iris top/bottom": ("iris_top", "iris_bot"), "under border / mirror": ("under_border", "under_mirror"), "scleral window": ("sclera_under", "sclera_plateau")}
Fu, Di = lin(j4), lin(j1); In = Fu - Di
gain = 1.0
for _ in range(6): gain *= (mean(R0, "iris_bot") / max(mean(srgb(Fu * gain), "iris_bot"), 1e-6)) ** 2.2
blk = float(np.nanmedian(R0[int(cy) - 40:int(cy) + 40, int(cx) - 40:int(cx) + 40]))   # real pupil-centre grey = black offset (upper bound: includes any true pupil signal)
imgs = {"real 8-bit": R0, "real - pupil black": R0 - blk, "model full 8-bit": srgb(Fu * gain), "model full linear": Fu, "direct linear": Di, "indirect linear": In}
res = {"frame": F0, "n_sclera_columns": ncols, "n_points": {k: len(v) for k, v in Rg.items()}, "ratios": {}, "indirect_share": {}}
for nm, (a, b) in RAT.items(): res["ratios"][nm] = {k: mean(v, a) / mean(v, b) for k, v in imgs.items()}
for key in Rg: res["indirect_share"][key] = mean(In, key) / mean(Fu, key)
res["real_black_offset"] = blk; json.dump(res, open(outp, "w"), indent=1)
print(f"f{F0}: sclera columns {ncols}; real pupil black {blk:.1f}; points", res["n_points"])
print(f"{'ratio':24s}" + "".join(f"{k:>19s}" for k in imgs))
for nm, v in res["ratios"].items(): print(f"{nm:24s}" + "".join(f"{x:19.3f}" for x in v.values()))
print("indirect share of the full light per region:", {k: round(v, 3) for k, v in res["indirect_share"].items()})
