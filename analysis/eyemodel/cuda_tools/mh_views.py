"""Extra views for the MonoHair re-run (coordinator / Valentin, item 3; groups from LASH_MATCH/montecarlo/REVIEW/F_views_gallery.md).
repo .venv, CPU only (CUDA_VISIBLE_DEVICES=-1). Frame classes from the closure agent's whole-hour signals (lid_phi.npy, lid_over_pupil.npz,
closures.json); RAW decoded SEQUENTIALLY, read-only, one pass per file; sensor fixed pattern removed as cl_tomo.clean.
Groups (C1 window 62480-63579 excluded; it supplies its own views):
  halfopen : lid over the pupil (trunc), steady (< 0.3 deg/frame), lid 0..12 deg: 12 frames from >= 6 events
  partial  : slow partial closures (closures.json events > 0.5 s), sharp (0.3..1.5 deg/frame): 12 frames from 4 events
  moving   : moving lid, sharp-ish (0.5..2 deg/frame), lid > 12 deg, not truncated: 8 TRAIN frames from 8 events
  open     : steady open at lid 12 / 24 / 28 deg: 3 frames
  heldout_reopen : moving-sharp frames from 6 OTHER events (held-out targets)
Pose of every view relative to the open reference O (frame 63520) = the closure agent's cl6 'open' method verbatim in spirit: DIS flow
O -> frame on the lash band + pretarsal skin, back-projected 3 mm in front of the lid-skin sphere, rotation about the globe centre
(dphi, roll) + slide (dx, dy, dz), soft-L1 least squares, start dphi = lid_phi(frame) - lid_phi(O). Views with median residual > 3 px
are DROPPED (poor pose). Writes mh/views/views.npz."""
import os, sys, json, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from scipy.optimize import least_squares
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
OUTC = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = ["LEFT_BN_070622V0215_20780207_165810.mp4", "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]; PART_N = [49380, 24119]; X0 = 235
OD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/mh/views/"; os.makedirs(OD, exist_ok=True)
rng = np.random.default_rng(0)
phi = np.load(OUTC + "lid_phi.npy"); Z = np.load(OUTC + "lid_over_pupil.npz"); CF = np.load(OUTC + "closure_frames.npz"); CJ = json.load(open(OUTC + "closures.json"))
sp = np.abs(np.r_[0, np.diff(phi)]); v = Z["valid"] & ~Z["closed"] & np.isfinite(phi); g_all = np.arange(len(phi)); notC1 = (g_all < 62480) | (g_all > 63579)
def events(mask, gap=60):
    idx = np.where(mask)[0]
    if not len(idx): return []
    cuts = np.where(np.diff(idx) > gap)[0]; return np.split(idx, cuts + 1)
def pick(mask, n_ev, per_ev, exclude=()):
    ev = [e for e in events(mask & notC1) if len(e) >= per_ev and not any(abs(int(e[0]) - x) < 300 for x in exclude)]
    ev = [ev[i] for i in np.linspace(0, len(ev) - 1, min(n_ev, len(ev))).round().astype(int)] if ev else []
    return [int(e[i]) for e in ev for i in np.linspace(0, len(e) - 1, per_ev + 2)[1:-1].round().astype(int)]
sel = {}
sel["halfopen"] = pick(v & Z["trunc"] & (sp < 0.3) & (phi > 0) & (phi < 12), 6, 2)
pc = np.zeros(len(phi), bool)
for e in CJ["partial_closures_over_0p5s"]: pc[max(0, e["start"] - 15):e["end"] + 15] = True
sel["partial"] = pick(pc & v & (sp > 0.3) & (sp < 1.5), 4, 3)
mv = v & ~Z["trunc"] & (sp > 0.5) & (sp < 2) & (phi > 12)
sel["moving"] = pick(mv, 8, 1)
sel["heldout_reopen"] = pick(mv, 16, 1, exclude=sel["moving"])[1::2][:6]
st = v & ~Z["trunc"] & (sp < 0.1) & notC1
sel["open"] = [int(g_all[st][np.argmin(np.abs(phi[st] - a))]) for a in (12.0, 24.0, 28.0)]
print({k: v_ for k, v_ in sel.items()}, flush=True)
want = sorted({g for v_ in sel.values() for g in v_} | {63520})
# fixed pattern (cl_tomo.fpn / clean, numpy)
cal = {}
def clean(im, part):
    if part not in cal:
        nm = ["calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz", "calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz"][part]
        c = np.load("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/" + nm); m = c["pix_mean_dev"].astype(np.float32)[:, X0:X0 + 1451]; bad = np.zeros((1080, 1451), np.uint8)
        for y, x in np.r_[c["hot"], c["dead"]]:
            if X0 <= x < X0 + 1451: bad[y, x - X0] = 1
        cal[part] = (m, cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0)
    m, bad = cal[part]; g = im.astype(np.float32) - m; med = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 5).astype(np.float32); g[bad] = med[bad]; return np.clip(g, 0, 255)
frames = {}
for part in (0, 1):
    loc = sorted(g - (PART_N[0] if part else 0) for g in want if (g >= PART_N[0]) == bool(part))
    if not loc: continue
    cap = cv2.VideoCapture(RAW + PARTS[part]); k = 0; todo = set(loc)
    while todo and k <= max(loc):
        if k in todo:
            ok, im = cap.read(); todo.discard(k)
            if ok: frames[k + (PART_N[0] if part else 0)] = clean(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X0 + 1451], part)
        else: cap.grab()
        k += 1
    cap.release(); print("part", part, "decoded", len(loc), flush=True)
# poses relative to O (cl6 'open' method)
O = frames[63520]; Ob = float(CF["border_q4"][63520] * 4)
half = lambda im: cv2.resize(np.clip(im, 0, 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
th = cv2.morphologyEx(O.astype(np.uint8), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
glint = cv2.dilate(((th > 18) | (O > 230)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
mask = np.zeros_like(O, bool); mask[int(max(0, Ob - 60)):int(Ob + 160), 40:1410] = True; mask &= ~glint
ys, xs = np.where(mask[::2, ::2]); s_ = rng.choice(len(xs), min(4000, len(xs)), replace=False); xs, ys = xs[s_], ys[s_]
pix = np.c_[xs * 2 + 0.5, ys * 2 + 0.5]; d = G.ray(pix[:, 0], pix[:, 1]); C = G.C_REF
b_ = (d * C).sum(-1); lam = -b_ - np.sqrt(np.maximum(b_ ** 2 - (C @ C - 13.36 ** 2), 0)); Xl = C + d * (lam - 3.0)[:, None]
def rot_z(P, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
def transform(p, P): return rot_z(G.rot_x(P, p[0]), p[1]) + p[2:5]
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); Oh = half(O)
out = dict(g=[], group=[], pose=[], resid=[], border=[], img=[])
for grp, gs in sel.items():
    for g in gs:
        if g not in frames: continue
        f = dis.calc(Oh, half(frames[g]), None); tgt = pix + 2 * f[ys, xs]
        res = lambda p: np.r_[(G.proj(transform(p, Xl))[0] - tgt).ravel(), p[3] / 0.3 * 3, p[4] / 0.3 * 3]
        s = least_squares(res, np.array([phi[g] - phi[63520], 0, 0, 0, 0.0]), loss="soft_l1", f_scale=1.5)
        r = float(np.median(np.linalg.norm(G.proj(transform(s.x, Xl))[0] - tgt, axis=1)))
        print(grp, g, "dphi %.2f (lid_phi %.2f) roll %.2f resid %.2f px" % (s.x[0], phi[g] - phi[63520], s.x[1], r), "KEPT" if r <= 3 else "DROPPED", flush=True)
        out["g"].append(g); out["group"].append(grp); out["pose"].append(s.x); out["resid"].append(r); out["border"].append(float(CF["border_q4"][g] * 4)); out["img"].append(frames[g].astype(np.uint8))
np.savez_compressed(OD + "views.npz", g=np.array(out["g"]), group=np.array(out["group"]), pose=np.array(out["pose"]), resid=np.array(out["resid"]), border=np.array(out["border"]),
                    img=np.array(out["img"]), O=O.astype(np.uint8), note=__doc__)
kept = np.array(out["resid"]) <= 3; print("kept", int(kept.sum()), "of", len(kept), {g: int(((np.array(out["group"]) == g) & kept).sum()) for g in sel}, flush=True)
