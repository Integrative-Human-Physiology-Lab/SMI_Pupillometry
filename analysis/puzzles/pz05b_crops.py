"""Puzzle 5b: limbus radius over the WHOLE hour from the 8 RIG_REFIT full-picture crops (picture px = full - 235; right eyes
flipped), measured with pz07's limbus method (sector profiles about a refined centre, template registration over the 8 frames),
next to the glint separation of the same frames and the 2-min binned separation. -> printed, PUZZLES/p5/crops.json"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pz07_collect as C
from pz07_limbreg import register
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p5/"; res = {}
TH = C.TH; DEG = (np.arange(360) + 0.5) % 360; LAT = (np.minimum(DEG, 360 - DEG) <= 60) | (np.abs(DEG - 180) <= 60)
for rid in sys.argv[1:]:
    P = np.load(RR + "glints/%s_pairs.npz" % rid)["rows"]; byg = {int(r[0]): r for r in P}; Z = np.load(RR + "crops/%s.npz" % rid)
    t_all = P[np.isfinite(P[:, 5]), 1] / 60; sep_all = np.hypot(*(P[np.isfinite(P[:, 5])][:, 7:9] - P[np.isfinite(P[:, 5])][:, 5:7]).T)
    bins = np.arange(0, t_all.max() + 5, 5); bm = [round(float(np.median(sep_all[(t_all >= a) & (t_all < a + 5)])), 1) if ((t_all >= a) & (t_all < a + 5)).sum() > 20 else None for a in bins]
    SP, meta = [], []
    for k in sorted(Z.files, key=int):
        g = int(k); r = byg.get(g)
        if r is None: continue
        G = np.ascontiguousarray(np.pad(Z[k], ((0, 0), (235, 1920 - 235 - Z[k].shape[1])))); B3 = cv2.GaussianBlur(G, (0, 0), 3.0).astype(np.float32)
        cx, cy, R = r[2], r[3], r[4]
        for _ in range(3):
            rr = C.limbus_profile(B3, G, cx, cy, R); m = np.isfinite(rr)
            if m.sum() < 60: break
            c, *_ = np.linalg.lstsq(C.HK[m], rr[m], rcond=None); cx, cy, R = cx + c[1], cy + c[2], c[0]
        SP.append(C.sector_profiles(B3, G, cx, cy, 384.0)); meta.append((g, r[1] / 60, float(np.hypot(r[7] - r[5], r[8] - r[6])), cx, cy))
    L, _ = register(np.array(SP, np.float16), 384.0, minf=5); Rl = []
    for i in range(len(L)):
        m = np.isfinite(L[i]) & LAT
        Rl.append(float(np.linalg.lstsq(C.HK[m][:, :3], L[i][m], rcond=None)[0][0]) if m.sum() >= 40 else np.nan)
    res[rid] = dict(binned_sep_5min=bm, frames=[dict(t_min=round(m_[1], 1), glint_sep=round(m_[2], 1), limbus_R=round(r_, 2)) for m_, r_ in zip(meta, Rl)])
    print(rid, "5-min glint sep:", bm); [print("   t %5.1f min  sep %6.1f  limbus R %7.2f" % (m_[1], m_[2], r_)) for m_, r_ in zip(meta, Rl)]
json.dump(res, open(OUT + "crops.json", "w"), indent=1)
