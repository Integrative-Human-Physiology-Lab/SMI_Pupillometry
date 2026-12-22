"""Which real 'streaks' under the border are LASH SHADOWS? (2026-12-22, coordinator (a)). Shadows move with the lid and lashes;
vessels and conjunctival texture move with the globe. Frames read SEQUENTIALLY from the clip (never seek), picture = video
columns 235..1686 (as lash_frames.py), sensor defects filled. Per frame t in a window around the reference frame:
  globe shift dg(t) = dark-blob (pupil) centroid shift; lid shift dl(t) = phase correlation of the high-passed lid skin + lash
  patch image-right above the border (x cx+250..cx+650, border-130..border-10).
Per pixel of the scleral window under the border (x > cx+250, border+3..+120 px, r > 446 px from the pupil centre): the
high-pass pattern HP (grey - Gaussian sigma 4) of frame t is shifted back by dl(t) and by dg(t) and compared with the reference
(squared difference, 15 px box), summed over frames where |dl - dg| > 1.5 px. score = log(E_globe / E_lid): > 0 lid-borne.
Streak pixels = dark ridges of the reference HP (< -1.5 grey). Qualified shadow pixels = streak AND score > 0.3; globe-borne =
streak AND score < -0.3. Writes the qualified mask (picture px, full res) + a picture. usage: shadow_qualify.py ref_frame lo hi input.json out_prefix"""
import sys, json, numpy as np, cv2
F0, LO, HI, ij, outp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"; X0, X1 = 235, 1686
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
zc = np.load(CAL, allow_pickle=False); dd = np.r_[zc["hot"], zc["dead"]].astype(int); dd = dd[(dd[:, 1] >= X0) & (dd[:, 1] < X1)]
DEF = np.zeros((1080, X1 - X0), np.uint8); DEF[dd[:, 0], dd[:, 1] - X0] = 1; DEF = cv2.dilate(DEF, np.ones((13, 13), np.uint8))
def fill(g):
    w = (1 - DEF).astype(np.float32); gf = g.astype(np.float32); num = cv2.GaussianBlur(gf * w, (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4); out = gf.copy(); m = DEF > 0; out[m] = num[m] / np.maximum(den[m], 1e-3); return out
cap = cv2.VideoCapture(CLIP); Fr = {}; i = 0
while i <= HI:
    ok, im = cap.read()
    if not ok: break
    if i >= LO: Fr[i] = fill(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X1])
    i += 1
cap.release()
J = json.load(open(ij)); fr = [f for f in J["frames"] if f["frame"] == F0]
lidX, lidY = (fr[0]["lidX"], fr[0]["lidY"]) if fr else (None, None)
def blob(g):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return np.array(cen[k]), np.sqrt(st[k, 4] / np.pi)
R = Fr[F0]; (c0, rp) = blob(R); cx, cy = c0
if lidX is None:
    sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py"); import lid_two_lines as LT
    d = LT.detect(np.clip(R, 0, 255).astype(np.uint8)); lidX = list(np.linspace(cx - 570, cx + 570, 40)); lidY = [float(np.polyval(d["border"], x)) for x in lidX]
hp = lambda g: g - cv2.GaussianBlur(g, (0, 0), 4)
yy, xx = np.mgrid[0:1080, 0:X1 - X0]; bord = np.interp(xx, lidX, lidY); rr = np.hypot(xx - cx, yy - cy)
win = (xx > cx + 250) & (xx < max(lidX) - 10) & (yy > bord + 3) & (yy < bord + 120) & (rr > 446)   # inside the measured contour's x-range (beyond it the border is a flat extrapolation)
lidp = (xx > cx + 250) & (xx < cx + 650) & (yy > bord - 130) & (yy < bord - 10)
ys, xs = np.where(lidp); ly0, ly1, lx0, lx1 = ys.min(), ys.max(), xs.min(), xs.max()
H0 = hp(R); Eg = np.zeros_like(H0); El = np.zeros_like(H0); used = []; hann = cv2.createHanningWindow((lx1 - lx0, ly1 - ly0), cv2.CV_32F)
def shift(a, d): M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]); return cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
for t, G in sorted(Fr.items()):
    if t == F0: continue
    (ct, _) = blob(G); dg = ct - c0
    (sx, sy), resp = cv2.phaseCorrelate(H0[ly0:ly1, lx0:lx1].astype(np.float32), hp(G)[ly0:ly1, lx0:lx1].astype(np.float32), hann); dl = np.array([sx, sy])
    used.append(dict(frame=t, dg=dg.round(2).tolist(), dl=dl.round(2).tolist(), resp=round(float(resp), 3), sep=round(float(np.linalg.norm(dl - dg)), 2)))
    if np.linalg.norm(dl - dg) <= 1.5 or resp < 0.05 or np.linalg.norm(dg) > 8 or np.linalg.norm(dl) > 12: continue   # blink frames (pupil lost, lid sweeping) excluded
    Ht = hp(G); El += cv2.blur((shift(Ht, dl) - H0) ** 2, (15, 15)); Eg += cv2.blur((shift(Ht, dg) - H0) ** 2, (15, 15))
nuse = sum(1 for u in used if u["sep"] > 1.5 and u["resp"] >= 0.05 and np.linalg.norm(u["dg"]) <= 8 and np.linalg.norm(u["dl"]) <= 12)
score = np.log((Eg + 1e-3) / (El + 1e-3)); streak = win & (H0 < -1.5)
shadow = streak & (score > 0.3); vessel = streak & (score < -0.3)
res = dict(frame=F0, window=[LO, HI], frames_used=nuse, motions=used, streak_px=int(streak.sum()), lid_borne_px=int(shadow.sum()), globe_borne_px=int(vessel.sum()), undecided_px=int((streak & ~shadow & ~vessel).sum()))
json.dump(res, open(outp + ".json", "w"), indent=1); np.save(outp + "_mask.npy", shadow); np.save(outp + "_frame.npy", R.astype(np.float32))   # the full-width reference frame (picture px)
print(f"f{F0}: frames used {nuse}/{len(used)}; streak px {res['streak_px']}: lid-borne (shadow) {res['lid_borne_px']}, globe-borne {res['globe_borne_px']}, undecided {res['undecided_px']}")
print("  motions (dg globe, dl lid, sep):", [(u["frame"], u["dg"], u["dl"], u["sep"]) for u in used][:30])
c = cv2.cvtColor(np.clip(R, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); c[shadow] = (0, 0, 255); c[vessel] = (255, 128, 0)
cv2.polylines(c, [np.stack([lidX, lidY], 1).astype(np.int32)], False, (0, 255, 0), 1)
yb = int(np.interp(cx + 420, lidX, lidY)); crop = c[max(0, yb - 120):yb + 180, int(cx + 200):int(cx + 700)]
cv2.putText(crop, f"f{F0}: red = lid-borne streak (shadow), blue = globe-borne (vessel/texture)", (6, 18), 0, 0.5, (0, 255, 255), 1)
cv2.imwrite(outp + ".png", cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
