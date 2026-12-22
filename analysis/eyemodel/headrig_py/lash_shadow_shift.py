"""Step 2a (2026-12-22): lash -> scleral-shadow DISPLACEMENT on real BN frames, measured (no model). For windows along the
upper lid border (image-right part, where Valentin saw scleral lash shadows), the dark-line pattern of the lashes ABOVE the
border (template: high-pass darkness, blurred to the shadows' blur) is searched for BELOW the border (on the sclera) over
2D shifts; normalised cross-correlation, peak = the window's lash -> shadow image displacement. A point light, a lash point
and its shadow are collinear in 3D, so their IMAGES are collinear: every displacement vector lies on a line through the
LED's image point E (possibly at infinity = an LED at the camera's depth). usage: lash_shadow_shift.py out.json frames..."""
import sys, json, numpy as np, cv2
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames/"
def pic(f):
    z = np.load(B + f"f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = [int(v) for v in z["crop"][:2]]
    P = np.full((1080, 1451), np.nan, np.float32); P[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g; return P, z["lid"]
def hp(P):   # darkness high-pass: local background (sigma 12) minus the image, >= 0
    Q = np.nan_to_num(P, nan=float(np.nanmean(P))); return np.maximum(cv2.GaussianBlur(Q, (0, 0), 12) - Q, 0)
out = []
for f in [int(v) for v in sys.argv[2:]]:
    P, lid = pic(f); H = hp(P); Hb = cv2.GaussianBlur(H, (0, 0), 3.5)   # lash pattern blurred like a penumbra
    ys, xs = np.mgrid[0:1080, 0:1451]; border = lid[0] * xs ** 2 + lid[1] * xs + lid[2]
    for xc in range(900, 1221, 40):
        bc = lid[0] * xc ** 2 + lid[1] * xc + lid[2]
        tm = (np.abs(xs - xc) < 45) & (ys < border - 6) & (ys > border - 70)       # lashes just above the border
        if tm.sum() < 2000: continue
        Y, X = np.nonzero(tm); T = Hb[Y, X]; T = (T - T.mean()) / (T.std() + 1e-6)
        best = None; S = {}
        for dy in range(0, 161, 4):
            for dx in range(-200, 201, 4):
                Y2, X2 = Y + dy, X + dx; ok = (Y2 < 1080) & (X2 >= 0) & (X2 < 1451)
                if ok.mean() < 0.95: continue
                ok &= (Y2 > border[np.clip(Y2, 0, 1079), np.clip(X2, 0, 1450)] + 6)      # target must lie BELOW the border (on the eye)
                if ok.mean() < 0.8: continue
                V = H[Y2[ok], X2[ok]]; t = T[ok]; V = (V - V.mean()) / (V.std() + 1e-6); s = float((t * V).mean()); S[(dx, dy)] = s
                if best is None or s > best[0]: best = (s, dx, dy)
        if best is None: continue
        sv = np.array(list(S.values())); out.append(dict(frame=f, x=xc, y=float(bc), ncc=best[0], dx=best[1], dy=best[2], z=float((best[0] - sv.mean()) / sv.std())))
        print(out[-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
