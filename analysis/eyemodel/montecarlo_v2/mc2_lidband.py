"""LID CONTOURS are never explained by lashes (Valentin 2026-12-25, corrected): real lashes AND lash shadows do live in the lid-margin and
lid-shadow ZONES, so the zones are NOT masked; the error is a strand placed exactly ALONG a contour (a strand used to explain an edge).
Contours at f531 (picture px, per column):
  margin   the checked lid border (fullrec/f531_border.npy; the lid-margin benchmark)
  shadow   the lid-lip shadow band, two contours (both used; by eye on f531 either can be "the" edge): its darkest row 2..25 px below the
           border (band_physics: minimum ~8 px below) and its lower dark->bright edge (max vertical gradient 3..40 px below), each smoothed
           along x (61 px running median + 31 px mean); measured median 10 / 20 px below the border
CONTOUR-HUGGER rule: a strand whose f531 projection has segments within 6 px of a contour AND within 25 deg of the contour tangent over > 30 %
  of its length. Crossing the zones at other angles is allowed.
  huggers(px)              per strand: hug fraction (max over the two contours), hugger flag
  hug_penalty_torch(q)     differentiable: lam x sum over segments of exp(-(d / 3)^2) x sigmoid((cos(angle) - cos 20 deg) / 0.02), lam 10
                           (~100+ for a strand hugging over half its length ~ a median accepted gain)
NOT yet done: the contours as an explicit fixed lid / shadow layer in the background (the motion background currently carries them).
__main__: counts for the current models -> REVIEW/lidcontour_counts.json + REVIEW/LIDCONTOUR_strands_<model>.png"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
D_PX, ANG_DEG, FRAC = 6.0, 25.0, 0.30          # widened 2026-12-25 (coordinator: temporal parallels just outside 3 px / 20 deg)
_C = None
def contours():
    """(margin y(x), shadow darkest row y(x), shadow lower edge y(x)) per picture column"""
    global _C
    if _C is None:
        b = DA.border531(); im, bad = DA.frame(DA.F531); g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), sigmaX=25, sigmaY=3); W = len(b); sh = np.full(W, np.nan)
        for x in range(W):
            y0 = int(round(b[x])) + 2; y1 = min(int(round(b[x])) + 25, g.shape[0] - 1)
            if 0 <= y0 < y1: sh[x] = y0 + int(np.argmin(g[y0:y1, x]))
        from scipy.ndimage import median_filter, uniform_filter1d
        sm = lambda v: uniform_filter1d(median_filter(np.interp(np.arange(W), np.arange(W)[np.isfinite(v)], v[np.isfinite(v)]), 61, mode="nearest"), 31, mode="nearest")
        g2 = cv2.GaussianBlur(im.astype(np.float32), (0, 0), sigmaX=15, sigmaY=2); gy = cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=5); ed = np.full(W, np.nan)
        for x in range(W):                                                       # the shadow band's LOWER edge (dark above -> bright below), 3..40 px below the border
            y0 = int(round(b[x])) + 3; y1 = min(int(round(b[x])) + 40, gy.shape[0] - 1)
            if 0 <= y0 < y1: ed[x] = y0 + int(np.argmax(gy[y0:y1, x]))
        _C = (b.astype(float), sm(sh), sm(ed))
    return _C
def _ang(y): return np.arctan(np.gradient(y))
def huggers(px):
    out = []
    for q in px:
        q = np.asarray(q, float); seg = np.diff(q, axis=0); L = np.linalg.norm(seg, axis=1); mid = 0.5 * (q[1:] + q[:-1]); a = np.arctan2(seg[:, 1], seg[:, 0]); best = 0.0
        for y in contours():
            W = len(y); xi = np.clip(np.round(mid[:, 0]).astype(int), 0, W - 1); d = np.abs(mid[:, 1] - y[xi]); da = np.abs(((a - _ang(y)[xi]) + np.pi / 2) % np.pi - np.pi / 2)
            hug = (d <= D_PX) & (da <= np.radians(ANG_DEG)) & (mid[:, 0] >= 0) & (mid[:, 0] < W); best = max(best, float((L * hug).sum() / max(L.sum(), 1e-9)))
        out.append(dict(hug_fraction=round(best, 3), hugger=bool(best > FRAC)))
    return out
def hug_penalty_torch(q, lam=10.0):
    import torch, math
    tot = 0.0
    for y in contours():
        yt = torch.as_tensor(y, dtype=torch.float32, device=q.device); at = torch.as_tensor(_ang(y), dtype=torch.float32, device=q.device); W = len(y)
        seg = q[:, 1:] - q[:, :-1]; mid = 0.5 * (q[:, 1:] + q[:, :-1]); xi = mid[..., 0].round().long().clamp(0, W - 1); d = mid[..., 1] - yt[xi]
        c = torch.abs(torch.cos(torch.atan2(seg[..., 1], seg[..., 0]) - at[xi]))
        tot = tot + (torch.exp(-(d / D_PX) ** 2) * torch.sigmoid((c - math.cos(math.radians(ANG_DEG))) / 0.02)).sum(1)
    return lam * tot
if __name__ == "__main__":
    from mc2_figs import u8, bgr, label, REV
    M = {"ens2_s2 (v2 best)": (DA.OUT + "step4/ens2_s2/joint.npz", "px"), "fit3f": (DA.OUT + "step3/fit3f/closed.npz", "px_f531"), "fit4": (DA.OUT + "step3/fit4/closed.npz", "px_f531"),
         "fit5": (DA.OUT + "step3/fit5/closed.npz", "px_f531")}
    if os.path.exists(DA.OUT + "step3/fit6/closed.npz"): M["fit6"] = (DA.OUT + "step3/fit6/closed.npz", "px_f531")
    obs = np.load(DA.OUT + "step2c/main/clump.npz")["obs"]; mg, sh, _ = contours(); xs = np.arange(len(mg)); res = {}
    for nm, (p, key) in M.items():
        z = np.load(p, allow_pickle=True); px = z[key]; H = huggers(px); n = sum(h["hugger"] for h in H)
        res[nm] = dict(n_strands=int(len(px)), contour_huggers=int(n), pct=round(100 * n / max(len(px), 1), 1), hugger_ids=[i for i, h in enumerate(H) if h["hugger"]],
                       hug_fractions_of_huggers=[h["hug_fraction"] for h in H if h["hugger"]])
        ov = bgr(u8(obs)).copy(); cv2.polylines(ov, [np.stack([xs, mg], 1).round().astype(np.int32)], False, (255, 255, 0), 1); cv2.polylines(ov, [np.stack([xs, sh], 1).round().astype(np.int32)], False, (255, 0, 255), 1); cv2.polylines(ov, [np.stack([xs, contours()[2]], 1).round().astype(np.int32)], False, (0, 165, 255), 1)
        for i, h in enumerate(H): cv2.polylines(ov, [np.round(px[i]).astype(np.int32)], False, (0, 0, 255) if h["hugger"] else (0, 200, 0), 1)
        cv2.imwrite(REV + f"LIDCONTOUR_strands_{nm.split(' ')[0]}.png", label(ov, [f"{nm}: {len(px)} strands; RED = CONTOUR-HUGGERS (within {D_PX:.0f} px of a contour and within {ANG_DEG:.0f} deg of its tangent over > {FRAC * 100:.0f} % of the length): {n}; green = others (crossing the zones is allowed)",
                                                                                 "cyan = lid margin (checked border); magenta = lid-lip shadow darkest row; orange = its lower edge (both smoothed); f531 raw, native px"]))
        print(nm, len(px), "huggers", n, flush=True)
    json.dump(dict(rule=dict(d_px=D_PX, angle_deg=ANG_DEG, min_fraction=FRAC), contours="margin = fullrec/f531_border.npy; shadow = darkest row 2-25 px below it AND the band lower edge (max gradient 3-40 px below), smoothed", models=res),
              open(REV + "lidcontour_counts.json", "w"), indent=1)
