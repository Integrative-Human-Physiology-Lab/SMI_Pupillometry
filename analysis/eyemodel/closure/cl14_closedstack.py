"""Step 2: the CLOSED-VIEW stack of closure C1 and the lash detector on it.
Stack: every sharp closed frame 62650..63440 (cl7 residual < 3 px, lid speed < 0.5 deg/frame) is lid-registered to the closed
reference 63000 through its cl7 pose, at the hanging-fringe depth (shell r = 13.36 + 4 mm; blur_model's lash bodies sit 4-6 mm in
front of the skin), part-1 fixed pattern removed; per-pixel MEDIAN. Four time-block sub-stacks (quarters of the frame list) give
the persistence test. The camera-fixed lower lid / lower lashes are smeared by the registration (they do not move with the lid).
Detector = LASH_MATCH/detector d4c core, unchanged (36-orientation elongated 2nd-derivative bank on the background-clipped log
image, NMS + hysteresis T_HI 7 / T_LO 3, junction-free pieces linked through crossings, MIN_LEN 18 px); only the zone and the root
reference are the closed view's: zone = below the closed margin - 10 px; root = the strand end nearer the margin.
Rules (the detector's physical ones, transcribed to the closed view):
  rooted     : the root end lies within 25 px of the margin (or extrapolates to it along its root heading within 60 px);
  hanging    : the strand leaves the margin downward (tip lower than root by >= 15 px) - upper lashes hang over the closed lid;
  persistence: found again (mean distance <= 4 px over >= 60 % of its points) in >= 2 of the 4 sub-stacks;
  not a lower lash: lower lashes do not move with the upper lid, so they are smeared in the lid-registered stack and in its
               sub-stacks; additionally a strand whose ridge is STRONGER in the camera-fixed (unregistered) median than in the
               registered stack is flagged 'camera-fixed' and dropped.
Per third: the root's margin point -> lid-skin shell -> O view through T_CO^-1 -> f531 x (inverse cl8) -> the detector's thirds.
usage: cl14_closedstack.py [C1|C3]. Writes closed_stack_<C>.npz, closed_lashes_<C>.json."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_common import *; from cl_margin import margin
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
sys.path.append(DET + "code")
import common as DC
from d4c_link import strength, pieces_from, link, smooth_poly, profile_vec
from d4_detect import nms
from d4b_trace import samp
CN = sys.argv[1] if len(sys.argv) > 1 else "C1"; CFG = dict(C1=dict(ref=63000, lo=62650, hi=63440), C3=dict(ref=66650, lo=66500, hi=66818))[CN]
W = np.load(OUT + f"windows/{CN}.npy", mmap_mode="r"); w0 = int(np.load(OUT + f"windows/{CN}_frames.npy")[0])
cal = np.load("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")
fpn = cal["pix_mean_dev"].astype(np.float32)[:, PIC_X0:PIC_X0 + 1451]
bad = np.zeros((1080, 1451), np.uint8)
for y, x in np.r_[cal["hot"], cal["dead"]]:
    if PIC_X0 <= x < PIC_X0 + 1451: bad[y, x - PIC_X0] = 1
bad = cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0
def clean(im):
    g = im.astype(np.float32) - fpn; m = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 5).astype(np.float32); g[bad] = m[bad]; return np.clip(g, 0, 255)
cp = np.load(OUT + f"pose/{CN}_closedM.npz"); cf, cP, cR = cp["frames"], cp["pose"], cp["resid"]
dp = np.abs(np.diff(cP[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]
use = [i for i, g in enumerate(cf) if CFG["lo"] <= g <= CFG["hi"] and sp[i] < 0.5 and cR[i] < 3 and np.all(np.isfinite(cP[i]))]
print("sharp closed frames", len(use), flush=True)
Y0 = 600; yy, xx = np.mgrid[Y0:1080, 0:1451].astype(np.float32)
d = G.ray(xx.ravel(), yy.ravel()); C = G.C; b = d @ C; r = 13.36 + 4.0; lam = -b - np.sqrt(np.maximum(b * b - (C @ C - r * r), 0)); Xr = C + d * lam[:, None]
def rot_z(P, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
REG, RAW = [], []
for i in use:
    p = cP[i]; Xt = rot_z(G.rot_x(Xr, p[0]), p[1]) + np.array([p[2], p[3], 0.0]); q, _ = G.proj(Xt)
    im = clean(np.array(W[int(cf[i]) - w0])); mx = q[:, 0].reshape(yy.shape).astype(np.float32); my = q[:, 1].reshape(yy.shape).astype(np.float32)
    REG.append(cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderValue=np.nan).astype(np.float16)); RAW.append(im[Y0:].astype(np.float16))
REG = np.stack(REG).astype(np.float32); RAW = np.stack(RAW).astype(np.float32)
stack = np.nanmedian(REG, 0); camfix = np.median(RAW, 0); q4 = np.array_split(np.arange(len(REG)), 4); subs = [np.nanmedian(REG[k], 0) for k in q4]
ref = clean(np.array(W[CFG["ref"] - w0])); xs_m, ym, _, _ = margin(ref.astype(np.uint8)); X = np.arange(1451.0)
my_ = np.interp(X, xs_m, np.nan_to_num(ym, nan=1079)); vis = np.interp(X, xs_m, np.isfinite(ym).astype(float)) > 0.5
np.savez_compressed(OUT + f"closed_stack_{CN}.npz", stack=stack.astype(np.float32), camfix=camfix.astype(np.float32), subs=np.stack(subs).astype(np.float32), y0=Y0,
                    frames=cf[use], margin_y=my_, margin_visible=vis, note="closed-view stack, lid-registered to the closed reference at shell r 13.36 + 4 mm; picture px rows y0..1079")
def full(img):
    out = np.full((1080, 1451), np.nan, np.float32); out[Y0:] = img; return out
def detect_closed(img):
    imgf, valid, Bg, S, th, sig = strength(full(img))
    YY, XX = np.mgrid[0:1080, 0:1451]
    zone = (YY > my_[None] - 10) & (YY < 1076) & (YY >= Y0 + 4) & vis[None] & (XX > 3) & (XX < 1447) & valid
    sat = cv2.dilate((imgf > 225).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    zr = S[zone & ~sat]; med = np.median(zr); noise = 1.4826 * np.median(np.abs(zr[zr < med] - med)); Sn = (S - med) / noise
    rid = nms(Sn, th) & zone & (Sn > 3.0); rid = cv2.dilate(rid.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(rid.astype(np.uint8), connectivity=8); mx = np.zeros(n); np.maximum.at(mx, lab.ravel(), Sn.ravel()); keep = mx >= 7.0; keep[0] = False
    chains = link(pieces_from(keep[lab]), 14, 30); out = []
    for Cn in chains:
        P = smooth_poly(Cn)
        if len(P) < 3: continue
        arc = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        if arc < 18: continue
        d0 = P[0, 1] - np.interp(P[0, 0], X, my_); d1 = P[-1, 1] - np.interp(P[-1, 0], X, my_)
        if abs(d1) < abs(d0): P = P[::-1]; d0, d1 = d1, d0
        tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; wd = profile_vec(imgf, P, tg)
        out.append(dict(P=P, root_dy=float(d0), arc=float(arc), width=wd[:, 0], dark=wd[:, 1], strength=samp(Sn, P[:, 0], P[:, 1])))
    return out, Sn
L, Sn = detect_closed(stack); subL = [detect_closed(s)[0] for s in subs]; _, Sn_cam = detect_closed(camfix)
def dist_frac(P, Q):
    if len(Q) == 0: return 0.0
    from scipy.spatial import cKDTree
    t = cKDTree(Q); dd, _ = t.query(P); return float((dd <= 4).mean())
res = []
for k, s in enumerate(L):
    P = s["P"]; root = P[0]; head = P[min(8, len(P) - 1)] - P[0]; head /= np.linalg.norm(head) + 1e-9
    dm = root[1] - np.interp(root[0], X, my_)
    ext = None
    if abs(dm) > 25 and head[1] < -0.2:                                 # extrapolate up the root heading to the margin
        tt = np.arange(0, 60); E = root[None] - tt[:, None] * head[None]; de = E[:, 1] - np.interp(E[:, 0], X, my_); hit = np.where(np.abs(de) <= 5)[0]; ext = int(tt[hit[0]]) if len(hit) else None
    rooted = abs(dm) <= 25 or ext is not None
    hanging = (P[-1, 1] - P[0, 1]) >= 15
    pers = sum(any(dist_frac(P, q["P"]) >= 0.6 for q in sl) for sl in subL)
    camf = float(np.median(samp(Sn_cam, P[:, 0], P[:, 1]))) > float(np.median(samp(Sn, P[:, 0], P[:, 1])))
    cls = "lash" if (rooted and hanging and pers >= 2 and not camf) else "rejected"
    why = [w for w, c in (("unrooted", not rooted), ("not hanging", not hanging), ("not persistent", pers < 2), ("camera-fixed", camf)) if c]
    res.append(dict(id=f"C{k:03d}", cls=cls, reasons=why, points_picture_px=P.round(1).tolist(), root_px=P[0].round(1).tolist(), root_to_margin_px=round(float(dm), 1),
                    root_extrapolated_px=ext, arc_px=round(s["arc"], 1), width_med_px=round(float(np.nanmedian(s["width"])), 2), darkness_med_grey=round(float(np.nanmedian(s["dark"])), 2),
                    strength_med=round(float(np.median(s["strength"])), 2), substacks_found=int(pers)))
# root -> lid-frame lash line (shell 13.36 in the closed reference) -> O through T_CO^-1 -> f531 x (inverse cl8 registration) -> thirds
TJ = json.load(open(OUT + f"pose/{CN}_TCO.json"))["rot_deg"]
def R3(rx, ry, rz):
    a, b_, c = np.radians([rx, ry, rz]); Rx_ = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry_ = np.array([[np.cos(b_), 0, np.sin(b_)], [0, 1, 0], [-np.sin(b_), 0, np.cos(b_)]])
    Rz_ = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Rz_ @ Ry_ @ Rx_
Rco = R3(TJ["rx"], TJ["ry"], TJ["rz"]); Mf2o = np.load(OUT + "O_ref.npz")["M_f531_to_O"]; Mi = np.linalg.inv(np.vstack([Mf2o, [0, 0, 1]]))[:2]
import lash_detect as LD
xsf = np.arange(1451, dtype=float); _, AL, _ = LD.lash_line(DC.border531(), xsf); okl = np.all(np.isfinite(AL), 1); seg = np.linalg.norm(np.diff(AL[okl], axis=0), axis=1)
Lmm = float(seg.sum()); cum = np.r_[0, np.cumsum(seg)]; thirds = np.interp(np.linspace(0, Lmm, 4), cum, xsf[okl])
for r_ in res:
    x, y = r_["root_px"]; y = float(np.interp(x, X, my_)); dd = G.ray(x, y); bq = dd @ G.C; lamr = -bq - np.sqrt(max(bq * bq - (G.C @ G.C - 13.36 ** 2), 0)); Pc = G.C + dd * lamr
    Po = Rco.T @ Pc; qo, _ = G.proj(Po); r_["root_f531_x"] = round(float(Mi[0] @ np.array([qo[0], qo[1], 1.0])), 1)
lash = [r for r in res if r["cls"] == "lash"]
rx_ = np.array([r_["root_f531_x"] for r_ in lash]); per3 = [int(((rx_ >= a) & (rx_ < b_)).sum()) for a, b_ in zip(thirds[:-1], thirds[1:])]
json.dump(dict(note=__doc__, closure=CN, n_frames=len(use), n_strands=len(res), n_lashes=len(lash), per_third_counts_temporal_to_nasal=per3, lash_line_mm=round(Lmm, 2), rejected_by=dict((w, sum(w in r["reasons"] for r in res)) for w in ("unrooted", "not hanging", "not persistent", "camera-fixed")),
               lashes=lash, rejected=[r for r in res if r["cls"] != "lash"]), open(OUT + f"closed_lashes_{CN}.json", "w"), indent=1)
print(CN, "strands", len(res), "lashes", len(lash), "per third", per3)
