"""Anchor tracks through C1's REOPENING (coordinator / Valentin 2026-12-24: diagnose the carry before deleting lashes).
CPU only (projection + raw pixels). For each closed-side anchor (3D, f531 lid frame, from step3/<tag>/closed.npz P3_closedfit), every
frame of the sequence  closed (pose_closed: lid pose o T_CO, the closure agent's rigid closed->open lid change)  ->  slow partial opening
(63415-63440, still sharp, closed-type poses)  ->  fast travel (63441-63460, blurred: skipped)  ->  open (pose_open)  ->  f531:
  - project the anchor through the Unity-rig camera with THAT frame's rigid pose;
  - evidence = black top-hat (11 px) of the raw frame (dark thin structure), sampled along the projected polyline shifted by d px along
    its normal (d = -25..25); the visible lash = the best d (peak contrast); departure = that d (0 = the projection sits on its lash)
Outputs: step3/<tag>/reopen_tracks.json and REVIEW/V_anchor_tracks_reopen_raw.png (rows = anchors, columns = frames, raw pixels:
red = the rigid projection, green = the same polyline moved onto its visible lash) + V_anchor_offsets.png (offset vs frame)."""
import os, sys, json, math
os.environ["CL_CPU"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "closure")); sys.path.insert(0, os.path.join(HERE, "..", "cuda_tools")); sys.path.insert(0, os.path.join(HERE, "..", "shader_render"))
from c1data import C1
import sr_lash as SL
TAG = sys.argv[1] if len(sys.argv) > 1 else "fixedsign"
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT = LM + f"montecarlo_v2/step3/{TAG}/"; REV = LM + "montecarlo_v2/REVIEW/"; os.makedirs(OUT, exist_ok=True)
D = C1(tco_from="V19"); M = np.load(LM + "closure/O_ref.npz")["M_f531_to_O"]; rx0 = math.radians(+float(M[1, 2]) / 15.5)   # SIGN FIXED 2026-12-24: +4.01 deg (the f531 root line lands on the O border at the same offset as on the f531 border only with +; with - it was 107 px off)
Rm = torch.tensor([[1, 0, 0], [0, math.cos(rx0), -math.sin(rx0)], [0, math.sin(rx0), math.cos(rx0)]], dtype=torch.float32)
v = np.load(LM + "montecarlo_v2/views/f531_tall_static.npz"); cam = SL.Cam(v["cam_pos"], v["cam_fwd"], v["cam_up"], float(v["cam_F"]), "cpu")
sys.path.insert(0, os.path.join(HERE, "..", "montecarlo_v2")); import mc2_data as DA
# ---- RE-LIFT the 16 closed-stack anchors with the FIXED f531 <-> O sign (the old lift forced the roots onto a root curve placed 8 deg
# wrong: roots 60 px off the closed margin). Same lift as mc2_closed (roots on the root curve +-3 mm, visible fraction free), CPU.
sys.path.insert(0, os.path.join(HERE, "..", "montecarlo")); import mc_geom as MG
RL = MG.RootLine(MG.anchors()); W_FIX = 0.09
REF = min(D.sets["closed_train"], key=lambda g: abs(g - 63000))
def to_closed(P, g): R, t = D.pose_closed(g); return (P @ Rm) @ R.float().T + t.float()
def proj(X): return cam.proj(X)[0]
rl_s = torch.linspace(0, RL.length, 600)
def lift(P2):
    with torch.no_grad(): rl_px = proj(to_closed(RL.torch_xyz(rl_s)[0][None], REF)[0]).numpy()
    G = np.array(np.meshgrid(np.arange(-80, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T; Gt = torch.as_tensor(G, dtype=torch.float32); best = None
    for PP in (P2, P2[::-1].copy()):
        s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
        for ds in (-3.0, -1.5, 0.0, 1.5, 3.0):
            s0 = min(max(s_near + ds, 0.0), float(RL.length)); tgt = torch.as_tensor(PP, dtype=torch.float32)
            Mg = torch.zeros(len(G), 13); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = W_FIX; Mg[:, 7] = 0.4
            with torch.no_grad():
                q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP))[None]; Pq = MG.curve_at(RL, Mg, q)
                e = (proj(to_closed(Pq.reshape(-1, 3), REF)).reshape(len(G), len(PP), 2) - tgt[None]).norm(dim=-1); L = torch.log1p((e / 2) ** 2).mean(1); j = int(torch.argmin(L))
            if best is None or float(L[j]) < best[0]: best = (float(L[j]), Mg[j].clone(), float(Gt[j, 4]), tgt)
    _, M0, f0v, tgt = best; raw = M0[None].clone().requires_grad_(True); f0 = torch.tensor([f0v]).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05); Q = tgt.shape[0]
    for it in range(150):
        opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
        e = (proj(to_closed(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q)[None]).reshape(-1, 3), REF)).reshape(1, Q, 2) - tgt[None]).norm(dim=-1)
        (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum()).backward(); opt.step()
    Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach(); P, _ = MG.lash_curves(RL, Mx); return P[0].detach(), float(e.detach().median())
J0 = json.load(open(LM + "closure/closed_lashes_C1.json")); PL, LERR = [], []
for L_ in J0["lashes"]:
    P2 = np.array(json.loads(L_["points_picture_px"]) if isinstance(L_["points_picture_px"], str) else L_["points_picture_px"], float)
    if len(P2) < 3: continue
    P2 = P2[np.linspace(0, len(P2) - 1, min(14, len(P2))).round().astype(int)]; P, err = lift(P2); PL.append(P); LERR.append(err)
PA = torch.stack(PL); NA = len(PA); print("re-lifted", NA, "anchors; lift error px", np.round(LERR, 1).tolist())
torch.save(dict(P=PA, lift_err=LERR, ref=REF), OUT + "anchors_relifted_fixedsign.pt")
FR = [63000, 63300, 63400, 63414, 63420, 63426, 63430, 63434, 63437, 63440, 63461, 63470, 63490, 63520, 63557, "f531"]
def pose_px(P, g):
    with torch.no_grad():
        if g == "f531": X = P
        else:
            R, t = (D.pose_closed(g) if g <= 63443 else D.pose_open(g)); X = (P @ Rm) @ R.float().T + t.float()
        q, _ = cam.proj(X); return q.numpy()
def image(g):
    if g == "f531": im, _ = DA.frame(DA.F531); return im.astype(np.float32)
    return D.frame(g).astype(np.float32)
def tophat(im): return cv2.morphologyEx(cv2.GaussianBlur(im, (0, 0), 0.8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
def resample(q, n=24):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, q[:, k]) for k in range(2)], 1)
DS = np.arange(-25, 26)
def offset_profile(th, q):
    q = resample(q); tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
    prof = []
    for d in DS:
        p = q + d * nrm; ok = (p[:, 0] > 1) & (p[:, 0] < th.shape[1] - 2) & (p[:, 1] > 1) & (p[:, 1] < th.shape[0] - 2)
        if ok.sum() < 8: prof.append(np.nan); continue
        prof.append(float(cv2.remap(th, p[ok, 0].astype(np.float32)[None], p[ok, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0].mean()))
    return np.array(prof), q, nrm
b531 = DA.border531()
def margin_y(g, x):
    if g == "f531": return float(np.interp(x, np.arange(len(b531)), b531))
    if g <= 63443: return float(np.interp(x, D.cp["margin_x"], D.cp["margin_y"][D.cidx[g]]))
    return float(np.interp(x, np.arange(len(D.bo)), D.bo))
tracks = {i: [] for i in range(NA)}; crops = {}
for g in FR:
    im = image(g); th = tophat(im)
    for i in range(NA):
        q = pose_px(PA[i:i + 1], g)[0]; prof, qs, nrm = offset_profile(th, q)
        if np.all(np.isnan(prof)): tracks[i].append(dict(frame=str(g), visible=False)); continue
        j = int(np.nanargmax(prof)); base = float(np.nanmedian(prof)); d = int(DS[j])
        tracks[i].append(dict(frame=str(g), visible=True, offset_px=d, contrast=round(float(prof[j] - base), 2), at_zero=round(float(prof[len(DS) // 2] - base), 2),
                              root_minus_margin_px=round(float(q[0, 1] - margin_y(g, q[0, 0])), 1)))
        crops[(i, str(g))] = (im, qs, qs + d * nrm)
json.dump(dict(frames=[str(g) for g in FR], anchors=NA, tracks=tracks, note="offset_px = normal shift of the rigid projection onto the darkest thin structure (black top-hat 11 px), -25..25; contrast = peak above the profile median"),
          open(OUT + "reopen_tracks.json", "w"), indent=1)
# ---- figure: raw pixels, rows = anchors, columns = frames
CW, CH = 150, 120
def crop(i, g):
    if (i, g) not in crops: return np.full((CH * 2, CW * 2, 3), 40, np.uint8)
    im, qa, qb = crops[(i, g)]; c = qa.mean(0); x0 = int(np.clip(c[0] - CW / 2, 0, im.shape[1] - CW)); y0 = int(np.clip(c[1] - CH / 2, 0, im.shape[0] - CH))
    a = cv2.cvtColor(np.clip(im[y0:y0 + CH, x0:x0 + CW], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); a = cv2.resize(a, (CW * 2, CH * 2), interpolation=cv2.INTER_NEAREST)
    for q, col in ((qa, (0, 0, 255)), (qb, (0, 220, 0))):
        cv2.polylines(a, [np.round((q - [x0, y0]) * 2).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    return a
rows = []
for i in range(NA):
    cells = []
    for g in FR:
        a = crop(i, str(g)); t = next(x for x in tracks[i] if x["frame"] == str(g))
        cv2.putText(a, f"{g}" + (f"  d {t['offset_px']:+d}" if t.get("visible") else "  out"), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(a)
    r = np.hstack(cells); lab = np.full((r.shape[0], 70, 3), 0, np.uint8); cv2.putText(lab, f"A{i}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2); rows.append(np.hstack([lab, r]))
head = np.full((60, rows[0].shape[1], 3), 0, np.uint8)
for k, t in enumerate(["ANCHOR TRACKS THROUGH C1's REOPENING, raw pixels x2 (nothing else drawn). red = the anchor projected with that frame's RIGID pose (closed: lid pose o T_CO;",
                       "open: open pose; f531: Rx(rx0)); green = the same curve moved sideways onto the darkest thin structure (its visible lash?); d = that shift in px. Frames 63441-63460 = fast travel, blurred, skipped."]):
    cv2.putText(head, t, (8, 22 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
fig = np.vstack([head] + rows); cv2.imwrite(REV + "V_anchor_tracks_reopen_raw.png", fig)
half = len(rows) // 2
cv2.imwrite(REV + "V_anchor_tracks_reopen_raw_part1.png", np.vstack([head] + rows[:half])); cv2.imwrite(REV + "V_anchor_tracks_reopen_raw_part2.png", np.vstack([head] + rows[half:]))
# ---- offsets vs frame
H, Wd = 420, 900; img = np.full((H, Wd, 3), 255, np.uint8); xs = lambda k: 60 + int(k * (Wd - 90) / (len(FR) - 1)); ys = lambda d: int(H / 2 - d * (H - 80) / 50)
cv2.line(img, (60, ys(0)), (Wd - 30, ys(0)), (0, 0, 0), 1)
for d in (-25, -10, 10, 25): cv2.putText(img, f"{d:+d}", (10, ys(d) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
for k, g in enumerate(FR): cv2.putText(img, str(g)[-3:], (xs(k) - 10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
pal = [(int(80 + 170 * ((i * 37) % 16) / 16), int(60 + 150 * ((i * 11) % 16) / 16), int(200 - 140 * ((i * 5) % 16) / 16)) for i in range(NA)]
for i in range(NA):
    pts = [(xs(k), ys(t["offset_px"])) for k, t in enumerate(tracks[i]) if t.get("visible")]
    for a, b in zip(pts[:-1], pts[1:]): cv2.line(img, a, b, pal[i], 1, cv2.LINE_AA)
cv2.putText(img, "normal offset (px) of each anchor's visible lash from its rigid projection, per frame (C1 closed -> reopening -> open -> f531)", (60, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite(REV + "V_anchor_offsets.png", img)
for i in range(NA): print(f"A{i}: " + " ".join(f"{t['frame'][-3:]}:{t['offset_px']:+d}/{t['root_minus_margin_px']:+.0f}" if t.get("visible") else f"{t['frame'][-3:]}:out" for t in tracks[i]))
for g in FR:
    v_ = [next(t for t in tracks[i] if t["frame"] == str(g)) for i in range(NA)]; v_ = [t["root_minus_margin_px"] for t in v_ if t.get("visible")]
    print(f"frame {g}: anchor root - lid margin median {np.median(v_):+.1f} px (n {len(v_)})")
