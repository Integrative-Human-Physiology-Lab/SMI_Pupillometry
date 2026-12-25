"""STEP 4, BLIND prediction test at f531 (nothing fitted): do the current 3D lashes, lit by the refit LEDs, predict the dark streaks on the
nasal sclera (the nice shadow x 940-1098, y 311-461; the second group x 1110-1260, y 420-560)? Observed = -log S (S = frame / eye-fixed
albedo of the hour, px_smap) high-passed at 25 px; predicted = -log T (px_shadow) the same. Score = correlation over the mask.
NULLS (same lashes, same mask): wrong lights; every lash slid along the lid by its own random 0.7-4 mm (200 draws); whole fringe slid.
Also the best 2D shift of the prediction (+-40 px): a high score only at a large shift = right pattern, wrong geometry."""
from px_common import *
import px_shadow as PS, px_motion as PM, torch
torch.set_num_threads(2); torch.set_grad_enabled(False)
ST = 2; EYE = PS.Eye(CAM); MC = DA.OUT
def hp(a, m, s=25 / ST):
    a0 = np.where(m, np.nan_to_num(a), 0).astype(np.float32); f = lambda v, k: cv2.GaussianBlur(v, (0, 0), k); w = m.astype(np.float32); return np.where(m, f(a0, 1.0) / np.maximum(f(w, 1.0), 1e-3) - f(a0, s) / np.maximum(f(w, s), 1e-3), 0)
def ncc(a, b, m): a, b = a[m] - a[m].mean(), b[m] - b[m].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
def lashes(tag):
    if tag == "ens2_s2_perlash": z = np.load(MC + "step4/ens2_s2_perlash/closed.npz"); return z["P3"], 2 * z["R"], np.clip(z["rho_pv"], 0.02, 0.95)
    z = np.load(MC + f"step4/{tag}/joint.npz"); return z["P3"], np.repeat(z["w"][:, None], z["P3"].shape[1], 1), np.repeat(z["rho"][:, None], z["P3"].shape[1], 1)
def slide(P, ds, rng=None):
    """slide lashes along the lid: rotation about the globe's vertical axis by ds / 13 mm + the contact line's height change"""
    c = np.load(DAT + "contact531.npz"); B = eye_hit(rays(c["x"], c["y"]), P531)[0]; o = np.argsort(B[:, 0]); y0 = np.interp(P[:, 0, 0], B[o, 0], B[o, 1]); Q = P - P531.T; an = (ds / 13.0)[:, None]; X = Q[..., 0] * np.cos(an) - Q[..., 2] * np.sin(an); Z = Q[..., 0] * np.sin(an) + Q[..., 2] * np.cos(an)
    Q = np.stack([X, Q[..., 1], Z], -1) + P531.T; Q[..., 1] += (np.interp(Q[:, 0, 0], B[o, 0], B[o, 1]) - y0)[:, None]; return Q
def pred(P, w, rho, L, x, y, rl=0.75):
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); return PS.shadow_T(t(P), t(w), t(rho), t(L), EYE, t(np.stack([x.ravel(), y.ravel()], 1)), rl=rl)[0].numpy().reshape(x.shape)
def main():
    z = np.load(DAT + "smap_nasal.npz"); x, y, A = z["x"], z["y"], z["A"]; im, _ = DA.frame(48686); import px_smap as SM; gl = SM.lin(cv2.GaussianBlur(im, (0, 0), 0.8))[y, x]
    th = cv2.dilate(((cv2.morphologyEx(u8(im), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)) > 25) | (im > 235)).astype(np.uint8), np.ones((7, 7), np.uint8))[y, x] > 0; c = np.load(DAT + "contact531.npz"); yc = np.interp(x[0], c["x"], c["y"]); d = y - yc[None]
    S = gl / A; S /= np.median(S[(d > 220) & (x > 960) & (x < 1200) & ~th]); m = (d > 10) & (d < 175) & (x > 925) & (x < 1236) & ~th & np.isfinite(S); O = hp(-np.log(np.clip(S, 0.05, 5)), m); np.savez(DAT + "obs531.npz", S=S, m=m, O=O)
    res = {}; rng = np.random.default_rng(0); panels = [text(cv2.cvtColor(cv2.resize(u8(np.where(m, 128 - 250 * O, 90)), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR), "OBSERVED log S, high-pass")]
    for tag in ("ens2_s2_perlash", "ens2_s2", "fit3f"):
        try: P, w, rho = lashes(tag)
        except Exception as e: print(tag, "missing", e); continue
        R = {}
        for nm, L in PM.LIGHTS.items():
            T = pred(P, w, rho, L, x, y); Q = hp(-np.log(np.clip(T, 0.02, 1)), m); s0 = ncc(O, Q, m); best = (-1,)
            for dy in range(-20, 21, 2):
                for dx in range(-20, 21, 2):
                    v = ncc(O, np.roll(np.roll(Q, dy, 0), dx, 1), m)
                    if v > best[0]: best = (v, dx * ST, dy * ST)
            R[nm] = dict(corr=round(s0, 3), covered=round(float((T[m] < 0.95).mean()), 3), best_shift=[round(best[0], 3), best[1], best[2]])
            if tag == "ens2_s2_perlash": panels.append(text(cv2.cvtColor(cv2.resize(u8(np.where(m, 128 - 250 * Q, 90)), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR), f"PRED {nm} r {s0:.2f}"))
        for nm in ("Nnear", "Nfar"):
            v = [ncc(O, hp(-np.log(np.clip(pred(slide(P, rng.choice([-1, 1], len(P)) * rng.uniform(0.7, 4, len(P))), w, rho, PM.LIGHTS[nm], x, y), 0.02, 1)), m), m) for _ in range(60)]; R[nm]["shuffled_lashes_p50_p95_max"] = np.percentile(v, [50, 95, 100]).round(3).tolist()
        res[tag] = R; print(tag); [print("   ", k, v) for k, v in R.items()]
    import json; json.dump(res, open(OUT + "step4_prediction_f531.json", "w"), indent=1); cv2.imwrite(REV + "4b_prediction_f531.png", vst([hst(panels[i:i + 3]) for i in range(0, len(panels), 3)]))
if __name__ == "__main__": main()
