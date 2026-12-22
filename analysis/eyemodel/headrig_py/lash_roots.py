"""Lash ROOT positions measured individually (Valentin: 'the root sits where it sits - no one line'). Per frame (closed /
mid-blink frames best; open frames near the margin too): the thin-ridge LASH map is skeletonised; every skeleton
branch that reaches the lid-margin band (within +-band px of the frame's lid contour = only a REFERENCE curve) gives
one root = its end nearest the contour. Recorded per root: x along the lid, signed offset from the contour (px; + =
below / toward the eye), local ridge direction (take-off angle in the image). Then per lid segment (5 equal parts of the
measured span): root density (per mm along the lid), offset mean/SD (the follicle band's spread across the margin
as seen), along-lid spacing irregularity (CV of neighbour gaps), merged over frames of the same phase class.
usage: lash_roots.py frames_dir out_prefix [px_per_mm = 67.3]"""
import sys, glob, json, numpy as np, cv2
from skimage.morphology import skeletonize
from skimage.measure import label
from skimage.filters import sato
SIG = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]   # blur scale search (px); defocused lashes peak at larger sigma
d, pre = sys.argv[1:3]; PXMM = float(sys.argv[3]) if len(sys.argv) > 3 else 67.3; ONLY = set(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
I = json.load(open(d + "/index.json")); band = 18
def cls(ph):
    if ph == "steady": return "open"
    o = int(ph.split("blink")[1][len(ph.split("blink")[1].lstrip("0123456789")) * 0:].split("+")[-1].split("-")[-1]) if False else None
    off = int(ph[ph.find("+") if "+" in ph else ph.rfind("-"):]) if ("+" in ph or ph.count("-") > 0) else 0
    return "closed" if -2 <= off <= 3 else ("mid" if -6 <= off <= 8 else "open")
R = []
for f in I["frames"]:
    if ONLY is not None and f["frame"] not in ONLY: continue
    z = np.load(f"{d}/f{f['frame']:05d}.npz", allow_pickle=False); lid = z["lid"]
    if not np.all(np.isfinite(lid)): continue
    x0, y0, x1, y1 = z["crop"]; L = z["lash"].astype(float) / 255
    try:
        ev = np.load(f"{d}/f{f['frame']:05d}_ev.npz", allow_pickle=False); L = np.maximum(ev["lash_ev"], ev["loggrad_ev"] // 2).astype(float) / 255 if ev["lash_ev"].any() else L   # event-gated (moving) lash evidence when available
    except FileNotFoundError: pass
    G = z["gray"].astype(np.float32) / 255.0
    # multi-scale ridge: per-pixel best scale (scale-normalised Sato is per-sigma; argmax over sigma = local line width,
    # i.e. the lash's blur: a lash out of the focal plane peaks at a larger sigma)
    stack = np.stack([sato(G, sigmas=[s_], black_ridges=True) for s_ in SIG]); best = np.array(SIG)[np.argmax(stack, 0)]
    L = np.maximum(L, (stack.max(0) / (np.percentile(stack.max(0), 99.5) + 1e-9)) * (L > 0))   # keep the region masking of step A
    sk = skeletonize(L > 0.25); lab = label(sk, connectivity=2); H, W = sk.shape
    ys, xs = np.nonzero(sk); ylid = np.polyval(lid, xs + x0) - y0; off = ys - ylid
    for k in range(1, lab.max() + 1):
        m = lab[ys, xs] == k
        if m.sum() < 12: continue
        o = off[m]; xi = xs[m]; yi = ys[m]
        near = np.abs(o) < band
        if not near.any(): continue
        j = np.argmin(np.abs(o)); rx, ry = xi[j], yi[j]
        far = np.argmax(np.hypot(xi - rx, yi - ry)); ang = np.degrees(np.arctan2(-(yi[far] - ry), xi[far] - rx))   # image direction root -> tip (deg, 0 = image right, 90 = up)
        R.append(dict(frame=f["frame"], cls=cls(f["phase"]), x=float(rx + x0), off=float(o[j]), ang=float(ang), length_px=float(np.hypot(xi[far] - rx, yi[far] - ry)), blur_sigma_px=float(np.median(best[yi, xi])), blur_sigma_tip_px=float(np.median(best[yi[np.hypot(xi - rx, yi - ry) > 0.6 * np.hypot(xi[far] - rx, yi[far] - ry)], xi[np.hypot(xi - rx, yi - ry) > 0.6 * np.hypot(xi[far] - rx, yi[far] - ry)]]))))
json.dump(R, open(pre + "_roots.json", "w"))
out = ["| class | frames | roots | segment | x range (px) | density (/mm) | offset mean (px) | offset SD (px / mm) | gap CV | median take-off dir (deg) | median length (mm) | blur sigma median / tip p90 (px) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for c in ("closed", "mid", "open"):
    rc = [r for r in R if r["cls"] == c]
    if len(rc) < 20: continue
    xs = np.array([r["x"] for r in rc]); lo, hi = np.percentile(xs, [3, 97]); edges = np.linspace(lo, hi, 6); nfr = len({r["frame"] for r in rc})
    for s in range(5):
        rs = [r for r in rc if edges[s] <= r["x"] < edges[s + 1]]
        if len(rs) < 5: continue
        o = np.array([r["off"] for r in rs]); g = []
        for fr in {r["frame"] for r in rs}:
            xx = np.sort([r["x"] for r in rs if r["frame"] == fr]); 
            if len(xx) > 2: dd = np.diff(xx); g.append(dd.std() / max(dd.mean(), 1e-6))
        dens = len(rs) / nfr / ((edges[s + 1] - edges[s]) / PXMM)
        out.append(f"| {c} | {nfr} | {len(rs)} | {s + 1} | {edges[s]:.0f}-{edges[s + 1]:.0f} | {dens:.1f} | {o.mean():+.1f} | {o.std():.1f} / {o.std() / PXMM:.2f} | {np.mean(g) if g else float('nan'):.2f} | {np.median([r['ang'] for r in rs]):.0f} | {np.median([r['length_px'] for r in rs]) / PXMM:.2f} | {np.median([r['blur_sigma_px'] for r in rs]):.1f} / {np.percentile([r['blur_sigma_tip_px'] for r in rs], 90):.1f} |")
open(pre + "_roots.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
