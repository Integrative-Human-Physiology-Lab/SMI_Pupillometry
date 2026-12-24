"""Step 1c: the OPEN reference view O of closure C1 (after the 7:21-7:49 closure): median of frames 63514..63530 (lid still to
< 1 px, cl6 open pose), fixed pattern of part 1 removed. Its lid border is taken from the f531 border (checked by eye, fullrec) by
a lid-band ECC affine registration f531 stack -> O on the high-passed log image (lashes + lid texture; rows 0..599). Used ONLY to
initialise the closed->open lid pose; f531 PIXELS are never used for fitting the lash volume. Writes O_ref.npz + a check picture."""
import numpy as np, cv2, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0])
cal = np.load("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")
fpn = cal["pix_mean_dev"].astype(np.float32)[:, PIC_X0:PIC_X0 + 1451]
bad = np.zeros((1080, 1451), np.uint8)
for y, x in np.r_[cal["hot"], cal["dead"]]:
    if PIC_X0 <= x < PIC_X0 + 1451: bad[y, x - PIC_X0] = 1
bad = cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0
def clean(im):
    g = im.astype(np.float32) - fpn; m = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 5).astype(np.float32); g[bad] = m[bad]; return g
O = np.median(np.stack([clean(np.array(W[g - w0])) for g in range(63514, 63531)]), 0).astype(np.float32)
S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, cv2.medianBlur(np.nan_to_num(S, nan=100).astype(np.uint8), 5).astype(np.float32))
hp = lambda g: (lambda L: L - cv2.GaussianBlur(L, (0, 0), 6))(np.log(np.maximum(g, 0) + 12))
a, b = hp(S[:560]), hp(O[:560]); a = np.clip(a, -0.3, 0.3); b = np.clip(b, -0.3, 0.3)
a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
# lash band of f531 (border - 260 .. border + 10) as template; translation search over O (the lid sits ~8 deg lower in O)
fb0 = np.load(FULLREC + "f531_border.npy"); tm = np.zeros(a.shape, np.uint8)
for x in range(1451): tm[int(max(0, fb0[x] - 260)):int(min(560, fb0[x] + 10)), x] = 1
best = (-2, 0, 0)
for dy in range(-40, 241, 4):
    for dx in range(-60, 61, 6):
        Mt = np.array([[1, 0, dx], [0, 1, dy]], np.float32); bw = cv2.warpAffine(b, Mt, (1451, 560), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        m = tm > 0; c = np.corrcoef(a[m], bw[m])[0, 1]
        if c > best[0]: best = (c, dx, dy)
print("translation search NCC %.3f dx %d dy %d" % best)
M = np.array([[1, 0, best[1]], [0, 1, best[2]]], np.float32)
cc, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), tm, 5)
print("ECC f531 -> O", round(cc, 3), M.round(3))
fb = np.load(FULLREC + "f531_border.npy"); X = np.arange(1451, dtype=np.float32)
# findTransformECC(template a = f531, input b = O): b(M [x, 1]) ~ a(x), i.e. p_O = M [p_f531, 1]
P = np.c_[X, fb, np.ones(1451)] @ M.T
bo = np.interp(X, P[:, 0], P[:, 1])
np.savez_compressed(OUT + "O_ref.npz", O=O, border=bo, ecc=cc, M_f531_to_O=M, frames=np.arange(63514, 63531), fpn_part=1)
v = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
for x in range(0, 1451, 3): cv2.circle(v, (x, int(bo[x])), 1, (0, 255, 0), -1)
cv2.imwrite(OUT + "_scratch/O_ref_border.png", cv2.resize(v[:700], None, fx=0.6, fy=0.6))
