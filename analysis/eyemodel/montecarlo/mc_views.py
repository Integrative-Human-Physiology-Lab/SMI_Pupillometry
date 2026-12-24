"""Training and held-out VIEWS for the Monte Carlo lash reconstruction (repo .venv; CPU only).

A view = one video frame at half resolution with everything the forward model needs:
  obs   grey (fixed-pattern offset of its part removed, hot / dead pixels filled: the closure agent's cl8 cleaning, same calib files)
  bg    measured lash-free background, linear light: grey CLOSING of the frame (ellipse 17 full px: removes structures thinner than
        about 0.2 mm, i.e. hairs), smoothed sigma 3 px
  mask  ROI = where lashes can project in this view (union of 3000 prior lashes under the view's pose, dilated), minus glints /
        hot pixels (white top-hat > 18 grey or > 230, dilated: blur_model's rule) and the frame border
  pose  rig (a_r deg, dx, dy, dz mm) relative to the f531 lid frame; prof (S, 3) the angle profile c0 + c1 u + c2 u^2 per exposure
        sub-step; sw (S) sub-step weights; eyeT; cx (pupil column, full px, for u)
Reopening frames (fullrec): rig = lash3d_r3's rigid pose of the reopening's steady frame relative to f531 (train reopenings), prof =
fullrec's per-frame lid coefficients relative to the steady frame, integrated over the exposure (e 0.35).  Other views: rig / prof
fitted by mc_pose.py (saved back into the view).
Groups: A = f531 + R16, R18, R30, R47 + the 7:21 closure (C1); B = f531 + R17, R20, R45 + the 17:14 closures (C2); HO = held-out
reopenings R19, LS784, R53 (the blur_model reopenings: K4 baseline available).
usage: mc_views.py build"""
import sys, os, json, glob, numpy as np, cv2
import mc_geom as MG
OUTV = MG.OUT + "views/"; os.makedirs(OUTV, exist_ok=True)
H2, W2 = MG.HPIC // 2, (MG.WPIC + 1) // 2
E_EXPO = 0.35
CAL = {0: "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz",
       1: "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz"}
PART0_N = 49380
_cal = {}
def calib(part):
    if part not in _cal:
        c = np.load(CAL[part]); fpn = c["pix_mean_dev"].astype(np.float32)[:, MG.OFF:MG.OFF + MG.WPIC]; bad = np.zeros((MG.HPIC, MG.WPIC), np.uint8)
        for y, x in np.r_[c["hot"], c["dead"]]:
            if MG.OFF <= x < MG.OFF + MG.WPIC: bad[y, x - MG.OFF] = 1
        _cal[part] = (fpn, cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0)
    return _cal[part]
def clean(im, g):
    fpn, bad = calib(0 if g < PART0_N else 1); x = im.astype(np.float32) - fpn
    m = cv2.medianBlur(np.clip(x, 0, 255).astype(np.uint8), 5).astype(np.float32); x[bad] = m[bad]; return np.clip(x, 0, 255), bad
def half(a):
    a = np.asarray(a, np.float32); a = np.pad(a, ((0, 0), (0, 2 * W2 - a.shape[1])), mode="edge"); return a.reshape(H2, 2, W2, 2).mean((1, 3))
def background(full):
    c = cv2.morphologyEx(full.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return MG.dec(half(cv2.GaussianBlur(c, (0, 0), 3)))
def glint_mask(full, bad):
    g = np.clip(full, 0, 255).astype(np.uint8); th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = ((th > 18) | (g > 230) | bad).astype(np.uint8); return half(cv2.dilate(m, np.ones((5, 5), np.uint8))) > 0

def make_view(name, full_raw, g, eyeT, cx, rig, prof, sw, kind, group, speed=0.0, extra=None):
    full, bad = clean(full_raw, g)
    v = dict(name=name, kind=kind, group=group, g=int(g), obs=half(full).astype(np.float32), bg=background(full).astype(np.float32),
             glint=glint_mask(full, bad), eyeT=np.asarray(eyeT, float), cx=float(cx), rig=np.asarray(rig, float), prof=np.asarray(prof, float).reshape(-1, 3),
             sw=np.asarray(sw, float), speed=float(speed))
    if extra: v.update(extra)
    return v

def roi_mask(v, RL, n=3000, seed=0):
    """union of prior lashes projected in this view (pose as stored), dilated; minus glints and a 4 px frame border"""
    import torch, mc_render as MR
    rng = np.random.default_rng(seed); M = np.zeros((n, 9), np.float32)
    M[:, 0] = rng.uniform(0, RL.length, n); M[:, 1] = rng.uniform(-0.5, 0.5, n); M[:, 2] = rng.uniform(3, 11, n); M[:, 3] = rng.uniform(-70, 50, n)
    M[:, 4] = rng.uniform(-15, 30, n); M[:, 5] = rng.uniform(-40, 40, n); M[:, 6] = 0.1; M[:, 7] = 1; M[:, 8] = M[:, 4]
    vv = dict(v); vv["mask"] = np.zeros((H2, W2)); VS = MR.ViewSet([vv])
    with torch.no_grad():
        P, _ = MG.lash_curves(RL, MG.T64(M)); q, _, _ = VS.transform(P)
    q = q[:, 0].reshape(n, -1, q.shape[-2], 2).cpu().numpy()                     # (n, S, K, 2)
    can = np.zeros((H2, W2), np.uint8)
    for i in range(n):
        for j in range(q.shape[1]):
            pts = q[i, j]
            if np.all(np.isfinite(pts)): cv2.polylines(can, [np.round(pts).astype(np.int32)], False, 1, 3)
    can = cv2.dilate(can, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = (can > 0) & ~v["glint"]; m[:4] = m[-4:] = False; m[:, :4] = m[:, -4:] = False
    return m.astype(np.float32)

def save(v): np.savez_compressed(OUTV + v["name"] + ".npz", **{k: (np.array(x) if not isinstance(x, str) else np.array(x)) for k, x in v.items()})
def load_view(name):
    z = np.load(OUTV + name + ".npz", allow_pickle=False); v = {k: z[k] for k in z.files}
    for k in ("name", "kind", "group"): v[k] = str(v[k])
    for k in ("g", "cx", "speed", "weight"):
        if k in v: v[k] = float(v[k])
    return v
def list_views(group=None):
    out = []
    for f in sorted(glob.glob(OUTV + "*.npz")):
        n = os.path.basename(f)[:-4]; z = np.load(f, allow_pickle=False); gr = str(z["group"])
        if group is None or group in gr.split("+"): out.append(n)
    return out

# --------------------------------------------------------------------------------------------------------------- builders
def reopening_views(rid, group, rig, max_speed=3.5, min_speed=0.25, every=1, all_frames=False):
    import bm_core as BC
    R = BC.Reo(rid); z = np.load(MG.FR + f"classified/{rid}.npz", allow_pickle=True); coef = R.coef; out = []
    for t in R.run:
        sp = float(R.speed[t])
        if not all_frames and t != R.il and (sp > max_speed or sp < min_speed): continue
        S = int(np.clip(np.ceil(sp * E_EXPO * 15.5 / 2.0), 1, 5)); taus = t + E_EXPO * ((np.arange(S) + 0.5) / S - 0.5)
        prof = []
        for tau in taus:
            f = int(np.clip(np.floor(tau), R.run[0], R.il - 1)); w = tau - f; prof.append(coef[f] * (1 - w) + coef[f + 1] * w)
        g = int(z["frames"][t]); v = make_view(f"{rid}_t{t:02d}", R.frame(t), g, R.eyeT, R.pupil_full[0], rig, np.array(prof), np.ones(S) / S, "reopen", group, sp,
                                            extra=dict(rid=rid, t=int(t), steady=int(t == R.il)))
        out.append(v)
    return out

def build():
    sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/blur_model")
    A = MG.anchors(); RL = MG.RootLine(A); r3 = json.load(open(MG.FR + "lash3d_r3_result.json"))["poses_train"]
    views = []
    f531 = cv2.imread(MG.LM + "BN_f531_raw_frame.png", 0)
    views.append(make_view("f531", f531, MG.REF_RAW, MG.REF_T, MG.CX531_FULL, [0, 0, 0, 0], [[0, 0, 0]], [1.0], "open", "A+B", 0.0))
    for rid, gr in [("R16", "A"), ("R18", "A"), ("R30", "A"), ("R47", "A"), ("R17", "B"), ("R20", "B"), ("R45", "B")]:
        a, dy, dz = r3[rid]; views += reopening_views(rid, gr, [a, 0.0, dy, dz])
    # held-out reopenings: every frame of the valid run; steady pose fitted later (mc_pose), rig = 0 placeholder
    for rid in ("R19", "LS784", "R53"):
        rig = [r3[rid][0], 0.0, r3[rid][1], r3[rid][2]] if rid in r3 else [0, 0, 0, 0]
        views += [dict(v, group="HO", kind="reopen_ho") for v in reopening_views(rid, "HO", rig, all_frames=True)]
    # closures: C1 (7:21) sharp slow frames from the closure agent's lid_flow (sharp flag; angle from the closed rest)
    zf = np.load(MG.LM + "closure/lid_flow.npz"); fr, sh, ang = zf["62627_frames"], zf["62627_sharp"], zf["62627_angle"]
    W1 = np.load(MG.LM + "closure/windows/C1.npy", mmap_mode="r"); w1 = int(np.load(MG.LM + "closure/windows/C1_frames.npy")[0])
    pick1 = [62590, 62595, 62610, 62616, 62634, 62640, 62645, 62700, 63000, 63300, 63405, 63413, 63420, 63426, 63430, 63434, 63437, 63440, 63462, 63500]
    for g in pick1:
        i = int(np.where(fr == g)[0][0]); assert sh[i], g
        views.append(make_view(f"C1_g{g}", np.array(W1[g - w1]), g, MG.REF_T, MG.CX531_FULL, [0, 0, 0, 0], [[0, 0, 0]], [1.0], "closure", "A", 0.0,
                               extra=dict(cl_angle=float(ang[i]))))
    # C2 (17:14 closures, 31029-31690): frames with the lid lowered >= 60 px below the window's open level and slow on both sides
    zc = np.load(MG.LM + "closure/closure_frames.npz"); B4 = zc["border_q4"] * 4; mean = zc["mean"]
    W2w = np.load(MG.LM + "closure/windows/C2.npy", mmap_mode="r"); w2 = int(np.load(MG.LM + "closure/windows/C2_frames.npy")[0])
    gs = np.arange(31029, 31691); open_lvl = np.median(B4[gs]); cand = []
    for g in gs:
        lowered = B4[g] - open_lvl; slow = max(abs(B4[g] - B4[g - 1]), abs(B4[g + 1] - B4[g])) <= 8
        if 60 <= lowered and slow and mean[g] >= 40: cand.append(g)
    cand = np.array(cand); pick2 = []
    for g in cand:                                             # thin to >= 3 frames apart
        if not pick2 or g - pick2[-1] >= 3: pick2.append(int(g))
    if len(pick2) > 16: pick2 = [pick2[k] for k in np.linspace(0, len(pick2) - 1, 16).round().astype(int)]
    opens = [31100, 31400, 31600]                                # open frames of the same period (lid at its open level)
    for g in pick2 + opens:
        views.append(make_view(f"C2_g{g}", np.array(W2w[g - w2]), g, MG.REF_T, MG.CX531_FULL, [0, 0, 0, 0], [[0, 0, 0]], [1.0], "closure" if g in pick2 else "open2", "B", 0.0,
                               extra=dict(border_px=float(B4[g]))))
    for v in views: save(v)
    print("views:", len(views), {g: sum(1 for v in views if g in v["group"].split("+")) for g in ("A", "B", "HO")}, "C2 picks", pick2, flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "build": build()
