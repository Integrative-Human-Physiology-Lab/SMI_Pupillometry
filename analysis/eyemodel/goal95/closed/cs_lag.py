"""Model-free: how alike are two closed frames as a function of the time between them, after the lid motion is taken out (affine, then a smooth flow; sharp frames only)? The scored frames are the 10 training-side frames."""
import os; os.environ["CL_CPU"] = "1"; os.environ["DEV"] = "1"
from cs_core import *
za = np.load(OUT95 + "frames_all.npz"); ax = {int(g): i for i, g in enumerate(za["g"])}; aI, w = za["I"], za["w"] / za["w"].max(); f8 = lambda x: np.clip(x * 1.5, 0, 255).astype(np.uint8); B = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
def reg(s, o, m, bs):
    M = np.eye(2, 3, dtype=np.float32)
    try:
        for b in bs: _, M = cv2.findTransformECC(B(o, b), B(s, b), M, cv2.MOTION_AFFINE, (3, 200, 1e-6), m.astype(np.uint8), 5)
    except cv2.error: return None
    a = cv2.warpAffine(s, M, (o.shape[1], o.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); fl = cv2.DISOpticalFlow_create(2).calc(f8(B(o, 1.)), f8(B(a, 1.)), None); fl = np.dstack([B(fl[..., i], 14) for i in (0, 1)]); return a, cv2.remap(a, (xt_ + fl[..., 0]).astype(np.float32), (yt_ + fl[..., 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
out = {}
for lo, hi in ((1, 1), (3, 4), (7, 9), (16, 20), (40, 60), (60, 90), (150, 200), (250, 350)):
    R = []
    for g in HE:
        o, m = IA[ix[g]].astype(np.float32), MA[ix[g]]; v = []
        for k in sorted([k for k in ax if lo <= abs(k - g) <= hi and (w[ax[k]] > .3 or hi == 1)], key=lambda k: -w[ax[k]])[:4]:
            q = [x for x in (reg(aI[ax[k]].astype(np.float32), o, m, b) for b in ((6., 1.5), (1.5,))) if x]
            if q: v.append([max(hp_corr(x[j], o, m) for x in q) for j in (0, 1)])
        if v: R.append(np.median(v, 0))
    out[f"{lo}-{hi}"] = dict(frames=len(R), affine=round(float(np.median([r[0] for r in R])), 3), affine_flow=round(float(np.median([r[1] for r in R])), 3)); print(lo, hi, out[f"{lo}-{hi}"], flush=True)
json.dump(out, open(OUT95 + "lag_curve.json", "w"), indent=1)
