"""Step 1a: per-frame lid pose WITHIN a state (closed / open) of a closure, from lid-borne image motion at full resolution.
DIS optical flow (OpenCV, preset MEDIUM, half resolution) from the state's reference frame to every frame of the state, sampled on
lid-borne pixels (closed: the PRETARSAL skin band 12..160 px above the lash line (rigid with the tarsus; the skin higher up deforms: 420 px gave 5 px median residual); open: the lash band + pretarsal skin under the brow fold),
glints masked (white top-hat > 18 grey or > 230: specular, not lid-rigid). Each sample is back-projected from the reference
camera onto the lid surface: closed = the lid-skin sphere r 13.36 mm (geom_bn), open = 3 mm in front of it (lash bodies).
Pose of frame t relative to the reference: P -> rot_z(roll) rot_x(dphi) P + (dx, dy, dz), rotations about the globe centre (the
fullrec / blur_model lid model + roll and a sideways slide). Robust least squares (soft-L1, 1.5 px), priors sigma: dy, dz 0.3 mm.
Frames with median flow residual > 3 px are flagged (fast / blurred).
usage: cl6_pose.py NAME WINDOW REF G0 G1 closed|open   -> closure/pose/NAME.npz"""
import numpy as np, cv2, sys, json
from scipy.optimize import least_squares
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
name, win, ref, g0, g1, state = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
HUP = int(os.environ.get("CL_HUP", "160"))   # closed: pretarsal band height above the lash line (px)
W = np.load(OUT + f"windows/{win}.npy", mmap_mode="r"); WF = np.load(OUT + f"windows/{win}_frames.npy"); w0 = int(WF[0])
fr = lambda g: np.array(W[g - w0])
half = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
R = fr(ref)
th = cv2.morphologyEx(R, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
glint = cv2.dilate(((th > 18) | (R > 230)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
# lid-borne mask from the reference frame's column profile: rows above the lash line (closed) / the lash band (open)
sm = cv2.GaussianBlur(R, (0, 0), 4).astype(np.float32); mask = np.zeros_like(R, bool)
if state == "closed":
    gy = np.diff(sm, axis=0)                                           # skin -> dark roots: strongest negative step below row 500
    for x in range(0, 1451, 8):
        y = 500 + int(np.argmin(gy[500:1070, x])); mask[max(0, y - HUP):y - 12, x:x + 8] = True
    depth_off = 0.0
else:
    z = np.load(OUT + "closure_frames.npz"); b = np.median(z["border_strips_q4"][ref]) * 4   # lash-band top (full px)
    mask[int(max(0, b - 60)):int(b + 160), 40:1410] = True; depth_off = 3.0
mask &= ~glint
ys, xs = np.where(mask[::2, ::2]); sel = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False); xs, ys = xs[sel], ys[sel]
pix = np.c_[xs * 2 + 0.5, ys * 2 + 0.5]
d = G.ray(pix[:, 0], pix[:, 1]); C = G.C
b_ = (d * C).sum(-1); lam = -b_ - np.sqrt(np.maximum(b_ ** 2 - (C @ C - 13.36 ** 2), 0)); X = C + d * (lam - depth_off)[:, None]
def rot_z(P, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
def transform(p, P): return rot_z(G.rot_x(P, p[0]), p[1]) + p[2:5]
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); Rh = half(R)
out = dict(frames=[], pose=[], resid=[], nflow=[])
prev = np.zeros(5)
for g in range(g0, g1):
    f = dis.calc(Rh, half(fr(g)), None); tgt = pix + 2 * f[ys, xs]
    def res(p):
        q, _ = G.proj(transform(p, X)); r = (q - tgt).ravel(); return np.r_[r, p[3] / 0.3 * 3, p[4] / 0.3 * 3]
    s = least_squares(res, prev, loss="soft_l1", f_scale=1.5)
    q, _ = G.proj(transform(s.x, X)); rr = np.linalg.norm(q - tgt, axis=1)
    out["frames"].append(g); out["pose"].append(s.x); out["resid"].append(float(np.median(rr))); prev = s.x if np.median(rr) < 3 else prev
os.makedirs(OUT + "pose", exist_ok=True)
np.savez_compressed(OUT + f"pose/{name}.npz", frames=np.array(out["frames"]), pose=np.array(out["pose"]), resid=np.array(out["resid"]), ref=ref, state=state,
                    mask=mask, note="pose = (dphi deg about x through globe centre, roll deg about z, dx, dy, dz mm) relative to ref")
P = np.array(out["pose"]); r = np.array(out["resid"])
print(name, "frames", len(P), "dphi range %.2f..%.2f" % (P[:, 0].min(), P[:, 0].max()), "roll %.2f..%.2f" % (P[:, 1].min(), P[:, 1].max()),
      "dx %.2f..%.2f" % (P[:, 2].min(), P[:, 2].max()), "resid med %.2f, >3px: %d" % (np.median(r), (r > 3).sum()))
