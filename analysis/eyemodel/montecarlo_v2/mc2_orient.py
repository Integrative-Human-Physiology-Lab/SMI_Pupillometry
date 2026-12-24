"""Image ORIENTATION FIELD of f531 and the held-out frames with Gaussian Haircut's own code (REUSED: TOOLS/GaussianHaircut/src/src/
preprocessing/calc_orientation_maps.py calc_orients, its default argparse settings: DoG 0.4 / 10, 180 Gabor orientations, sigma 1.8 / 2.4,
frequency 0.23, patch 64; Neural Haircut / GH use these maps for their orientation loss; Chai et al. 2012 introduced the approach).
Runs in the GH venv (skimage), under the GPU lock. The angle convention of the map is resolved against a structure-tensor orientation
(sigma 2 px) on strongly oriented band pixels: the mapping (theta, pi - theta, theta +- pi/2) with the smallest circular error is used.
Output: montecarlo_v2/orient/orient.npz: theta (rad, picture x right / y down, [0, pi), 0 = horizontal), conf (GH variance: lower =
more confident), for f531 and the held-out frames; convention.json."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("orientation maps (GH calc_orients)")
import numpy as np, cv2
import mc2_data as DA
GHSRC = "D:/Komisaruk_Lab/Iris Study/TOOLS/GaussianHaircut/src/src"; sys.path.insert(0, GHSRC + "/preprocessing"); import calc_orientation_maps as CO
OUT = DA.OUT + "orient/"; os.makedirs(OUT, exist_ok=True)
def st_orient(img, s=2.0):
    g = img.astype(np.float32); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), s); j22 = cv2.GaussianBlur(gy * gy, (0, 0), s); j12 = cv2.GaussianBlur(gx * gy, (0, 0), s)
    ang = 0.5 * np.arctan2(2 * j12, j11 - j22) + np.pi / 2                                    # line direction = gradient + 90 deg
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / (j11 + j22 + 1e-6); return np.mod(ang, np.pi), coh
def main():
    res = {}; band = DA.band_mask()
    for g in (DA.F531,) + DA.HELD:
        im, _ = DA.frame(g); rgb = np.repeat(im[..., None], 3, -1).astype(np.float64) / 255.0
        od, ov, _ = CO.calc_orients(rgb, 0.4, 10, 1, 180, 1, 1, 1, 64)
        res[g] = (od.astype(np.float32) / 180.0 * math.pi, ov.astype(np.float32)); mc2_gpu.guard("orient")
    th0, cf0 = res[DA.F531]; im, _ = DA.frame(DA.F531); st, coh = st_orient(im)
    m = band & (coh > 0.6) & (cf0 < np.percentile(cf0[band], 30))
    def cerr(a, b): d = np.abs(a - b) % np.pi; return float(np.median(np.minimum(d, np.pi - d)))
    cands = {"theta": th0, "pi-theta": np.mod(np.pi - th0, np.pi), "theta+pi/2": np.mod(th0 + np.pi / 2, np.pi), "pi/2-theta": np.mod(np.pi / 2 - th0, np.pi)}
    errs = {k: cerr(v[m], st[m]) for k, v in cands.items()}; best = min(errs, key=errs.get)
    conv = lambda t: {"theta": t, "pi-theta": np.mod(np.pi - t, np.pi), "theta+pi/2": np.mod(t + np.pi / 2, np.pi), "pi/2-theta": np.mod(np.pi / 2 - t, np.pi)}[best]
    np.savez_compressed(OUT + "orient.npz", **{f"theta_{g}": conv(res[g][0]) for g in res}, **{f"conf_{g}": res[g][1] for g in res}, st_theta=st, st_coh=coh)
    json.dump(dict(errors_deg={k: round(math.degrees(v), 2) for k, v in errs.items()}, chosen=best, n_px=int(m.sum())), open(OUT + "convention.json", "w"), indent=1)
    print("convention", best, {k: round(math.degrees(v), 1) for k, v in errs.items()})
if __name__ == "__main__": main()
