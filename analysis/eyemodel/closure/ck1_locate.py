"""Clump step 1: Valentin's lash clump (right of the iris, L Scratch clip f91-100; depth/README v9: caster tracked as a whole,
110 x 100 px band-pass template at f99 (1280, 175) full px = (1045, 175) picture px). Locate it in the f531 stack (prior from the LS85 registration, template refinement) (the geometry of
every fullrec registration), and define its silhouette there: pixels of the band-pass (sigma 2 - 30) log image darker than
-0.06 inside the clump box, largest connected component + its neighbours within 6 px. Writes clump/clump_f531.npz and a picture."""
import numpy as np, cv2, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
CL = np.load(LM + "depth/v4/_clip_LScratch_u8.npy", mmap_mode="r")
S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))
bp = lambda g: (lambda L: cv2.GaussianBlur(L, (0, 0), 2) - cv2.GaussianBlur(L, (0, 0), 30))(np.log(np.asarray(g, np.float32) + 12))
f99 = np.array(CL[99]).astype(np.float32); B99 = bp(f99); Bs = bp(S)
cx, cy = 1045, 175; T = B99[cy - 50:cy + 50, cx - 55:cx + 55].copy()
# prior position in f531 through fullrec's checked registration f531 -> LS85 steady frame (raw 48259 = clip f104; the lid moves
# < 0.1 deg between f99 and f104): inverse affine of lashid/LS85.npz; then template refinement within +-25 px
A = np.load(FULLREC + "lashid/LS85.npz", allow_pickle=True)["affine"].astype(np.float64); Ai = cv2.invertAffineTransform(A)
px, py = Ai @ np.array([cx, cy, 1.0]); px, py = int(round(px)), int(round(py)); print("prior f531 position", px, py)
Tw = cv2.warpAffine(B99, Ai, (1451, 1080))[py - 50:py + 50, px - 55:px + 55]      # the f99 template brought into f531 geometry
sub = Bs[py - 75:py + 75, px - 80:px + 80]; r = cv2.matchTemplate(sub, Tw, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r)
sx, sy = px - 80 + ml[0] + 55, py - 75 + ml[1] + 50; T = Tw; print("clump in f531 at picture (%d, %d), NCC %.2f (f99 at %d, %d)" % (sx, sy, mv, cx, cy))
box = (sx - 60, sx + 60, sy - 55, sy + 55)
P = Bs[box[2]:box[3], box[0]:box[1]]; m = (P < -0.06).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); core = (lab == k).astype(np.uint8)
grow = cv2.dilate(core, np.ones((13, 13), np.uint8)); sil = (m & grow).astype(bool)
ys, xs = np.where(sil); pts = np.c_[xs + box[0], ys + box[2]].astype(np.float32)
np.savez_compressed(OUT + "clump/clump_f531.npz", pts_pic=pts, box=np.array(box), ncc=mv, template_f99=T, f99_xy=np.array([cx, cy]), f531_xy=np.array([sx, sy]),
                    darkness=-P[sil])
v = cv2.cvtColor(np.clip(S, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); z = v[box[2] - 60:box[3] + 140, box[0] - 80:box[1] + 80].copy()
zz = z.copy(); zz[ys + 60, xs + 80] = (0, 0, 255); out = np.hstack([cv2.resize(z, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.resize(cv2.addWeighted(z, 0.5, zz, 0.5, 0), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)])
cv2.imwrite(OUT + "clump/clump_f531_check.png", out); print("silhouette px", len(pts))
