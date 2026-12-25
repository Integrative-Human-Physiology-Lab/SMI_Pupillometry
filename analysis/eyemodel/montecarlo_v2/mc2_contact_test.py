"""Valentin's contact hypothesis (2026-12-24): "they should squeeze a bit... touching the other lashes on the bottom": in the CLOSED state the
upper lashes press on the lower lash fringe / lower lid and DEFLECT, so closed-state shapes are contact-deformed; only the ROOT (position,
depth, root-near direction) carries to the open lid. CPU only.
TEST per closed-stack anchor (re-lifted with the fixed sign in its traced closed frame), scored on f531 with the same image model as sr_lash
(erf capsule coverage, measured optics 81.7 / 0.5 / 1.06, occluder z-buffer, fit3f's f531 background, pseudo-Huber sigma 4):
  (1) FULL lash carried rigidly;  (2) its ROOT THIRD only;  (3) ROOT KEPT (s, dr fixed), free shape refitted on f531 (take-off, curl,
  yaw, length; 150 Adam steps, weak priors).
If Valentin is right: (2) and (3) gain at f531 while (1) does not -> the closed / open discrepancy sits in the tips / contact zone.
Outputs: step3/contact/contact_test.json, REVIEW/Y_contact_test.png (per anchor: closed raw with the anchor and the lower-lid zone,
f531 raw with full carry (red), root third (yellow), refitted free shape (green))."""
import os, sys, json, math
os.environ["CL_CPU"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("closure", "cuda_tools", "montecarlo"): sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from c1data import C1
import mc_geom as MG, mc2_data as DA
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT = LM + "montecarlo_v2/step3/contact/"; os.makedirs(OUT, exist_ok=True); REV = LM + "montecarlo_v2/REVIEW/"
FOCUS, APER, SIG0, SIG_N, BLACK, SPAN, GAM = 81.7, 0.5, 1.06, 4.0, 14.0, 241.0, 0.45
enc = lambda L: BLACK + SPAN * torch.clamp(L, 1e-6, None) ** GAM
dec = lambda g: torch.clamp((torch.as_tensor(g, dtype=torch.float32) - BLACK) / SPAN, 1e-4, None) ** (1 / GAM)
D = C1(tco_from="V19"); M = np.load(LM + "closure/O_ref.npz")["M_f531_to_O"]; rx0 = math.radians(+float(M[1, 2]) / 15.5)
Rm = torch.tensor([[1, 0, 0], [0, math.cos(rx0), -math.sin(rx0)], [0, math.sin(rx0), math.cos(rx0)]], dtype=torch.float32)
v = np.load(LM + "montecarlo_v2/views/f531_tall_static.npz"); C0 = torch.tensor(v["cam_pos"], dtype=torch.float32); FW = torch.tensor(v["cam_fwd"], dtype=torch.float32)
UP = torch.tensor(v["cam_up"], dtype=torch.float32); FW = FW / FW.norm(); UP = UP - (UP @ FW) * FW; UP = UP / UP.norm(); RT = torch.cross(UP, FW, dim=0); FPX = float(v["cam_F"])
zocc_all = torch.as_tensor(np.where(np.isfinite(v["zocc"]), v["zocc"], 1e9), dtype=torch.float32)
def proj(X):
    w = X - C0; z = (w * FW).sum(-1); sx = 1451 / 2 + FPX * (w * RT).sum(-1) / z; sy = 1080 / 2 + FPX * (w * UP).sum(-1) / z; return torch.stack([1451 - 1 - sx, 1080 - sy], -1), z
RL = MG.RootLine(MG.anchors()); rl_s = torch.linspace(0, RL.length, 600)
REF = min(D.sets["closed_train"], key=lambda g: abs(g - 63000))
def to_closed(P, g): R, t = D.pose_closed(g); return (P @ Rm) @ R.float().T + t.float()
# ---- f531 data: raw, mask, fit3f's background (linear), occluder depth
z3 = np.load(LM + "montecarlo_v2/step3/fit3f/closed.npz", allow_pickle=True)
obs = torch.as_tensor(np.nan_to_num(z3["f531_obs"]), dtype=torch.float32); msk = torch.as_tensor(np.nan_to_num(z3["mask"]) > 0, dtype=torch.float32)
T3 = np.clip(np.nan_to_num(z3["f531_T"], nan=1.0), 0.05, 1.0); P3l = dec(np.nan_to_num(z3["f531_pred"])).numpy(); l_l = float(z3["l_m"])
B = torch.as_tensor((P3l - l_l * (1 - T3)) / T3, dtype=torch.float32).clamp(1e-4, 1.0); H, W = obs.shape
def lash_T(P, wv, rho, rect):
    """coverage-based transmission of strands P (N, K, 3) on rect (x0, y0, w, h): sr_lash's image model in torch"""
    q, z = proj(P); N, K = P.shape[:2]; wpx = wv * FPX / z; sd = APER * FPX * (z - FOCUS).abs() / (z * FOCUS) / 4.0; sg_ = torch.sqrt(sd ** 2 + SIG0 ** 2)
    x0, y0, w, h = rect; ys, xs = torch.meshgrid(torch.arange(y0, y0 + h, dtype=torch.float32), torch.arange(x0, x0 + w, dtype=torch.float32), indexing="ij"); p = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
    zo = zocc_all[y0:y0 + h, x0:x0 + w].reshape(-1); S = torch.zeros(h * w)
    for l in range(N):
        a, b = q[l, :-1], q[l, 1:]; e = b - a; L2 = (e * e).sum(-1).clamp(min=1e-12); hh = (((p[None] - a[:, None]) * e[:, None]).sum(-1) / L2[:, None]).clamp(0, 1)
        dv = p[None] - a[:, None] - hh[..., None] * e[:, None]; dd = torch.sqrt((dv * dv).sum(-1) + 1e-12)
        zi = z[l, :-1, None] + hh * (z[l, 1:, None] - z[l, :-1, None]); vis = (zi <= zo[None]).float()
        ww = 0.5 * (wpx[l, :-1, None] + hh * (wpx[l, 1:, None] - wpx[l, :-1, None])); sg = sg_[l, :-1, None] + hh * (sg_[l, 1:, None] - sg_[l, :-1, None]); sg = torch.sqrt(sg * sg + 1 / 12) * math.sqrt(2)
        m = (0.5 * (torch.erf((ww - dd) / sg) + torch.erf((ww + dd) / sg)) * vis).amax(0); S = S + torch.log1p(-(rho[l] * m).clamp(max=0.999))
    return torch.exp(S).reshape(h, w)
def loss_rect(T, rect):
    x0, y0, w, h = rect; sl = (slice(y0, y0 + h), slice(x0, x0 + w)); r = (enc(B[sl] * T + l_l * (1 - T)) - obs[sl]) / SIG_N; return ((torch.sqrt(1 + r * r) - 1) * msk[sl]).sum()
def rect_of(P, pad=25):
    q, _ = proj(P.detach()); q = q.reshape(-1, 2); x0 = int(max(0, q[:, 0].min() - pad)); x1 = int(min(W, q[:, 0].max() + pad)); y0 = int(max(0, q[:, 1].min() - pad)); y1 = int(min(H, q[:, 1].max() + pad))
    return (x0, y0, x1 - x0, y1 - y0) if (x1 - x0 > 8 and y1 - y0 > 8) else None
def gain(P, rect):
    wv = torch.full(P.shape[:2], 0.09) * torch.linspace(1, 0.35, P.shape[1])[None]; T = lash_T(P, wv, torch.full((P.shape[0],), 0.4), rect)
    return float(loss_rect(torch.ones_like(T), rect) - loss_rect(T, rect))
# ---- re-lift the anchors in their traced closed frame (fixed sign), keep the MARKS
def lift(P2):
    with torch.no_grad(): rl_px = proj(to_closed(RL.torch_xyz(rl_s)[0][None], REF)[0])[0].numpy()
    G = np.array(np.meshgrid(np.arange(-80, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T; Gt = torch.as_tensor(G, dtype=torch.float32); best = None
    for PP in (P2, P2[::-1].copy()):
        s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
        for ds in (-3.0, -1.5, 0.0, 1.5, 3.0):
            s0 = min(max(s_near + ds, 0.0), float(RL.length)); tgt = torch.as_tensor(PP, dtype=torch.float32)
            Mg = torch.zeros(len(G), 13); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = 0.09; Mg[:, 7] = 0.4
            with torch.no_grad():
                qq = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP))[None]; e = (proj(to_closed(MG.curve_at(RL, Mg, qq).reshape(-1, 3), REF))[0].reshape(len(G), len(PP), 2) - tgt[None]).norm(dim=-1)
                L = torch.log1p((e / 2) ** 2).mean(1); j = int(torch.argmin(L))
            if best is None or float(L[j]) < best[0]: best = (float(L[j]), Mg[j].clone(), float(Gt[j, 4]), tgt)
    _, M0, f0v, tgt = best; raw = M0[None].clone().requires_grad_(True); f0 = torch.tensor([f0v]).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05); Q = len(tgt)
    for it in range(150):
        opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
        e = (proj(to_closed(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q)[None]).reshape(-1, 3), REF))[0].reshape(1, Q, 2) - tgt[None]).norm(dim=-1)
        (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum()).backward(); opt.step()
    return torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0], float(e.detach().median()), tgt.numpy()
J0 = json.load(open(LM + "closure/closed_lashes_C1.json")); rows = []; figs = []
im_c = D.frame(REF).astype(np.float32); im_f = np.nan_to_num(z3["f531_obs"])
for L_ in J0["lashes"]:
    P2 = np.array(json.loads(L_["points_picture_px"]) if isinstance(L_["points_picture_px"], str) else L_["points_picture_px"], float)
    if len(P2) < 3: continue
    P2 = P2[np.linspace(0, len(P2) - 1, min(14, len(P2))).round().astype(int)]; Mk, lerr, tgt = lift(P2)
    Pf, _ = MG.lash_curves(RL, Mk[None]); Pf = Pf.detach()                                   # the FULL lash in the f531 frame
    Pr = Pf[:, :8]                                                                             # ROOT THIRD (first 7 of 20 segments)
    rect = rect_of(Pf)
    if rect is None: rows.append(dict(id=L_["id"], note="outside f531")); continue
    g_full = gain(Pf, rect); g_root = gain(Pr, rect)
    # (3) root kept, free shape refitted at f531
    idx = torch.tensor([2, 3, 4, 5, 8]); d_ = torch.zeros(5, requires_grad=True); opt = torch.optim.Adam([d_], lr=0.05); M0k = Mk.clone()
    for it in range(150):
        opt.zero_grad(); Mx = M0k.index_add(0, idx, d_ * torch.tensor([0.3, 8.0, 3.0, 8.0, 3.0])); Mx = torch.cat([Mx[:2], Mx[2:3].clamp(min=1.0), Mx[3:]]); Pq, _ = MG.lash_curves(RL, Mx[None])
        wv = torch.full(Pq.shape[:2], 0.09) * torch.linspace(1, 0.35, Pq.shape[1])[None]; T = lash_T(Pq, wv, torch.tensor([0.4]), rect)
        (loss_rect(T, rect) + 0.5 * (d_ ** 2).sum()).backward(); opt.step()
    with torch.no_grad(): Mx = M0k.index_add(0, idx, d_.detach() * torch.tensor([0.3, 8.0, 3.0, 8.0, 3.0])); Mx = torch.cat([Mx[:2], Mx[2:3].clamp(min=1.0), Mx[3:]]); Pg, _ = MG.lash_curves(RL, Mx[None])
    g_free = gain(Pg, rect); dshape = (Mx - M0k)[idx].tolist()
    # where do the carried and refitted lashes differ along the lash (root -> tip), in f531 px
    qf = proj(Pf)[0][0].numpy(); qg = proj(Pg)[0][0].numpy(); dev_along = np.linalg.norm(qf - qg, axis=1)
    rows.append(dict(id=L_["id"], lift_err_px=round(lerr, 2), gain_full=round(g_full, 1), gain_root_third=round(g_root, 1), gain_root_kept_free_shape=round(g_free, 1),
                     shape_change=dict(zip(["length_mm", "takeoff_deg", "curl0", "yaw_deg", "curl1"], [round(x, 2) for x in dshape])),
                     deviation_px_root_mid_tip=[round(float(dev_along[0]), 1), round(float(dev_along[len(dev_along) // 2]), 1), round(float(dev_along[-1]), 1)]))
    # figure cell: closed raw (anchor + its traced polyline) | f531 raw (full red, root third yellow, free shape green)
    qc = proj(to_closed(Pf[0], REF))[0].numpy(); cc = qc.mean(0); xa = int(np.clip(cc[0] - 90, 0, 1451 - 180)); ya = int(np.clip(cc[1] - 70, 0, 1080 - 140))
    a = cv2.cvtColor(np.clip(im_c[ya:ya + 140, xa:xa + 180], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); a = cv2.resize(a, (360, 280), interpolation=cv2.INTER_NEAREST)
    cv2.polylines(a, [np.round((tgt - [xa, ya]) * 2).astype(np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA); cv2.polylines(a, [np.round((qc - [xa, ya]) * 2).astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
    x0, y0, w, h = rect; cf = qf.mean(0); xb = int(np.clip(cf[0] - 90, 0, 1451 - 180)); yb = int(np.clip(cf[1] - 70, 0, H - 140))
    b = cv2.cvtColor(np.clip(im_f[yb:yb + 140, xb:xb + 180], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); b = cv2.resize(b, (360, 280), interpolation=cv2.INTER_NEAREST)
    for qq, col in ((qf, (0, 0, 255)), (qf[:8], (0, 230, 255)), (qg, (0, 220, 0))): cv2.polylines(b, [np.round((qq - [xb, yb]) * 2).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    cv2.putText(a, f"{L_['id']} CLOSED {REF}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1); cv2.putText(b, f"f531: full {g_full:.0f} root {g_root:.0f} free {g_free:.0f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    figs.append(np.hstack([a, b, np.zeros((280, 6, 3), np.uint8)])); print(rows[-1], flush=True)
ok = [r for r in rows if "gain_full" in r]
summ = dict(n=len(ok), median_gain_full=float(np.median([r["gain_full"] for r in ok])), median_gain_root_third=float(np.median([r["gain_root_third"] for r in ok])),
            median_gain_root_kept_free_shape=float(np.median([r["gain_root_kept_free_shape"] for r in ok])),
            frac_free_better_than_full=float(np.mean([r["gain_root_kept_free_shape"] > r["gain_full"] for r in ok])),
            median_deviation_px_root_mid_tip=np.median([r["deviation_px_root_mid_tip"] for r in ok], 0).tolist())
json.dump(dict(summary=summ, anchors=rows, note=__doc__), open(OUT + "contact_test.json", "w"), indent=1); print(json.dumps(summ, indent=1))
cols = 2; grid = [np.hstack(figs[i:i + cols] + [np.zeros_like(figs[0])] * (cols - len(figs[i:i + cols]))) for i in range(0, len(figs), cols)]
head = np.zeros((84, grid[0].shape[1], 3), np.uint8)
for k, t in enumerate(["VALENTIN'S CONTACT HYPOTHESIS: closed lashes press on the lower fringe and DEFLECT, so only the ROOT carries to the open lid.",
                       "left: CLOSED raw (magenta = the closure agent's traced anchor, red = our lifted 3D lash);  right: f531 raw: red = the full lash carried rigidly,",
                       "yellow = its root third only, green = root KEPT + free shape refitted at f531. Numbers = gain at f531 (Huber units; > 0 = explains the frame).",
                       f"median gain: full {summ['median_gain_full']:.0f}, root third {summ['median_gain_root_third']:.0f}, root kept + free shape {summ['median_gain_root_kept_free_shape']:.0f}; deviation full vs free root / mid / tip {np.round(summ['median_deviation_px_root_mid_tip'], 0).tolist()} px"]):
    cv2.putText(head, t, (8, 18 + 19 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(REV + "Y_contact_test.png", np.vstack([head] + grid)); print("figure", REV + "Y_contact_test.png")
