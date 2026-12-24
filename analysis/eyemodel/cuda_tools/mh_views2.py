"""Extra views for the MonoHair re-run (item 3), with per-view lid poses from the Monte Carlo agent (LASH_MATCH/montecarlo/views,
poses.json: 'mc_pose' fits on fullrec reopenings and closure C2; their convention mc_render.transform: f531 lid frame, rot_x(a) rot_y(yaw)
rot_z(roll) + slide, then a column-dependent lid angle profile prof (a0 + a1 u + a2 u^2), exposure samples sw; camera C_REF - eyeT).
repo .venv, CPU only. My own first attempt (mh_views.py: DIS flow from O to frames elsewhere in the hour) failed for all 41 frames
(4-70 px residual), so the Monte Carlo agent's validated poses are used instead.
Per view: the MC transform of ~4000 envelope points (O lid frame -> f531 lid frame by Rx(rx0), as cl12) is approximated by ONE rigid
pose in the O lid frame with camera C_REF (6-dof least squares); views with median residual > 2 px (the profile is too non-rigid for
MonoHair's rigid Camera) or MC pose score hp < 0.45 are DROPPED. Groups: C2 closure + creep (19 frames), fullrec train reopenings
R16-R47 (moving-sharp frames): TRAIN; reopenings R19, LS784, R53 (the MC agent's held-out set): HELD-OUT targets.
C1 views of the MC set are skipped (C1 is covered by the closure agent's own poses and holds my held-out closed / creep frames).
RAW frames decoded sequentially, read-only, full resolution, fixed pattern removed. Writes mh/views/views2.npz."""
import os, sys, json, glob, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from scipy.optimize import least_squares
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
MC = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo/"; OC = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/"; T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"; PARTS = ["LEFT_BN_070622V0215_20780207_165810.mp4", "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]; PART_N = [49380, 24119]; X0 = 235
PJ = json.load(open(MC + "poses.json")); M = np.load(OC + "O_ref.npz")["M_f531_to_O"]; rx0 = -float(M[1, 2]) / 15.5
def rx(P, d): a = np.radians(d); y, z = P[..., 1], P[..., 2]; return np.stack([P[..., 0], y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)], -1)
def ry(P, d): a = np.radians(d); x, z = P[..., 0], P[..., 2]; return np.stack([x * np.cos(a) + z * np.sin(a), P[..., 1], -x * np.sin(a) + z * np.cos(a)], -1)
def rz(P, d): a = np.radians(d); x, y = P[..., 0], P[..., 1]; return np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), P[..., 2]], -1)
def proj(P, C):
    v = P - C; z = v @ G.Fw; sx = G.W / 2 + G.F * (v @ G.Rt) / z; sy = G.H / 2 + G.F * (v @ G.Up) / z; return np.stack([G.W - 1 - sx, G.H - sy], -1)
def mc_px(v, XO):
    """MC mc_render.transform (numpy) for O-frame points: full picture px, exposure-weighted mean over the samples"""
    P = rx(XO, rx0); rig = np.r_[np.asarray(v["rig"], float), np.zeros(6 - len(v["rig"]))]; C = G.C_REF - np.asarray(v["eyeT"], float)
    P1 = rz(ry(rx(P, rig[0]), rig[4]), rig[5]) + rig[1:4]; col = proj(P1, C)[:, 0] + X0; u = (col - float(v["cx"])) / 400.0
    q = 0; sw = np.asarray(v["sw"], float); prof = np.asarray(v["prof"], float)
    for k in range(len(sw)):
        ang = prof[k, 0] + prof[k, 1] * u + prof[k, 2] * u ** 2
        q = q + sw[k] * proj(np.stack([rx(p[None], a)[0] for p, a in zip(P1, ang)]), C)
    return q / sw.sum()
E = np.load(T9 + "mh/envelope.npz")["P"]; rng = np.random.default_rng(0); XO = E[rng.choice(len(E), 4000, replace=False)].astype(float)
XO = XO[(np.linalg.norm(XO - XO.mean(0), axis=1) < 12)]
def rigid(p): return rz(ry(rx(XO, p[0]), p[1]), p[2]) + p[3:6]                     # X_e = Rz Ry Rx X_O + t (camera C_REF)
out = dict(name=[], g=[], group=[], pose=[], resid=[], hp=[])
for f in sorted(glob.glob(MC + "views/*.npz")):
    nm = os.path.basename(f)[:-4]
    if nm.startswith("C1_") or nm == "f531": continue
    v = np.load(f, allow_pickle=True); hp = float(PJ.get(nm, {}).get("hp", np.nan)); src = str(v["pose_src"])
    grp = "heldout_reopen" if nm.split("_")[0] in ("R19", "LS784", "R53") else ("closure_C2" if nm.startswith("C2_") else "reopen_train")
    tgt = mc_px(v, XO); ok = (tgt[:, 0] > 0) & (tgt[:, 0] < G.W) & (tgt[:, 1] > 0) & (tgt[:, 1] < G.H)
    res = lambda p: (proj(rigid(p), G.C_REF)[ok] - tgt[ok]).ravel()
    p0 = np.r_[rx0 + float(np.r_[np.asarray(v["rig"], float)][0]) + float(np.asarray(v["prof"])[0, 0]), 0, 0, *np.asarray(v["rig"], float)[1:4]]
    s = least_squares(res, p0, loss="soft_l1", f_scale=1.0); r = float(np.median(np.linalg.norm(res(s.x).reshape(-1, 2), axis=1)))
    keep = r <= 2.0 and (np.isnan(hp) or hp >= 0.45)
    print(nm, grp, "src", src[:30], "hp %.3f" % hp, "rigid resid %.2f px" % r, "KEPT" if keep else "DROPPED", flush=True)
    if keep: out["name"].append(nm); out["g"].append(int(v["g"])); out["group"].append(grp); out["pose"].append(s.x); out["resid"].append(r); out["hp"].append(hp)
# decode the kept frames at full resolution (sequential, one pass per file)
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
    loc = sorted({g - (PART_N[0] if part else 0) for g in out["g"] if (g >= PART_N[0]) == bool(part)})
    if not loc: continue
    cap = cv2.VideoCapture(RAW + PARTS[part]); k = 0; todo = set(loc)
    while todo and k <= max(loc):
        if k in todo:
            ok_, im = cap.read(); todo.discard(k)
            if ok_: frames[k + (PART_N[0] if part else 0)] = clean(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X0 + 1451], part).astype(np.uint8)
        else: cap.grab()
        k += 1
    cap.release()
img = np.array([frames[g] for g in out["g"]])
CF = np.load(OC + "closure_frames.npz"); border = np.array([float(CF["border_q4"][g] * 4) for g in out["g"]])
np.savez_compressed(T9 + "mh/views/views2.npz", name=np.array(out["name"]), g=np.array(out["g"]), group=np.array(out["group"]), pose=np.array(out["pose"]), resid=np.array(out["resid"]),
                    hp=np.array(out["hp"]), border=border, img=img, note=__doc__)
gr = np.array(out["group"]); print("kept", len(gr), {k: int((gr == k).sum()) for k in ("closure_C2", "reopen_train", "heldout_reopen")}, flush=True)
