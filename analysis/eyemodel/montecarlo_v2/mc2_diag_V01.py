"""V01 DIAGNOSTIC (coordinator 2026-12-25; kept OUT of every fit: outputs only in montecarlo_v2/diag_V01/, never read by a fit). ONE strand
(ens2_s2 strand STRAND, a generic flood strand, the one following V01 most) refined ALONE against f531 in V01's crop with the hair INPAINTED out of
the background (cv2 Telea across the curve, 6 px), the other strands fixed; with and without the 0.36 rad turn hinge. Reports single-strand
coverage of V01 (within 3 px), length / turn / depth. Derived from mc2_v01_quick.py:
QUICK LOCAL per-lash camouflage test on Valentin's sanity feature V01 (coordinator 2026-12-25: "in ~1 minute"). Only the ens2_s2 strands
whose f531 projection touches the V01 crop (x 1065 y 228, 120 x 90 px, +20 px) are refined, for STEPS Adam steps against f531 (48686) in that
crop (+40 px margin for the blur), ens2_s2's own fitted background FIXED. Per strand: root width 50-110 um, uniform shaft to fk 0.50-0.85 then a
smoothstep taper to a 5-15 um tip, darkness from thickness (Beer-Lambert, root transmission 0.20-0.80, prior 0.39 +- 0.06), centre-line
offsets cubic in arc fraction (position / orientation / curvature / depth: the thin-lens blur follows), prior sd 0.25 mm; turn hinge 0.36 rad.
Scores V01 as the sanity gate does (darkening vs the common step-2c no-lash fit, reproduced fraction, PASS >= 50 %) and the lash cover
(1 - T) along the feature. NOTE: V01 is a held-out SANITY feature; this quick test fits the f531 pixels of its crop (which contain it):
it answers "can the found lash be morphed to explain it", not a held-out test. The held-out check is the full stage (mc2_perlash.py)."""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("V01 diagnostic")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
from mc2_figs import SANITY, along, u8, diff, zoom, bgr, label, hstack_pad, vstack_pad, REV
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06; dev = RD.dev; SIG_N = 4.0; STEPS = int(os.environ.get("Q_STEPS", "300")); t0 = time.time()
z = np.load(DA.OUT + "step4/ens2_s2/joint.npz", allow_pickle=True); ref = np.load(DA.OUT + "step2c/main/clump.npz")
obs = z["obs"]; Bg = z["B"]; mask = z["mask"] > 0; l_lash = float(z["l_m"]); p_none = ref["p_none"]
F = next(f for f in json.load(open(SANITY))["features"] if f["id"].startswith("V01")); Pf = np.array(F["polyline_picture_px"])
CX, CY, CW, CH = 1065, 228, 120, 90; M_ = 40; VX, VY = CX - M_, CY - M_; VW, VH = CW + 2 * M_, CH + 2 * M_
px = z["px"]; touch = np.array([int(os.environ.get("D_STRAND", "83"))]); HINGE = os.environ.get("D_HINGE", "1") == "1"; OUTD = DA.OUT + "diag_V01/"; os.makedirs(OUTD, exist_ok=True)
print(f"{len(touch)} of {len(px)} strands touch the V01 crop", flush=True)
A = MG.anchors(); RL = MG.RootLine(A)
Mk = torch.tensor(z["marks"], dtype=torch.float32, device=dev); Mk = torch.cat([Mk[:, :2], Mk[:, 2:3].clamp(min=1.0), Mk[:, 3:]], 1)
with torch.no_grad(): _, wv = MG.lash_curves(RL, Mk); R_all = wv / Mk[:, 6:7] * 0.045
P_all = torch.tensor(z["P3"], dtype=torch.float32, device=dev); rho_all = torch.tensor(z["rho"], dtype=torch.float32, device=dev).clamp(0.05, 0.97)
others = np.setdiff1d(np.arange(len(px)), touch); sel = torch.tensor(touch, device=dev)
P0, R0, rho0 = P_all[sel], R_all[sel], rho_all[sel]; N = len(touch)
scene = SC.Scene(); Rf = RD.Renderer(scene); view = RD.View(scene.cam, VX, VY, VW, VH, ss=3)
def lash_pv(R, view, P, Rad, rho_pv, sides=6):
    """mc2_render.Renderer.lash_layers with a PER-VERTEX darkness (N, K); otherwise identical"""
    if P.shape[0] == 0: return torch.ones(view.h, view.w, device=dev)
    V, Tl, lid = RD.tube_mesh(P, Rad, sides); rast, clip, Tr, no = R.raster(view, V, Tl)
    tid = rast[..., 3:4].long() - 1; is_l = (tid >= no).float()
    z_all = torch.cat([(R.oV - view.C) @ view.fw, (V - view.C) @ view.fw]); rho_v = torch.cat([torch.zeros(R.oV.shape[0], device=dev), rho_pv.reshape(-1).repeat_interleave(sides)])
    A_, _ = RD.dr.interpolate(torch.stack([rho_v, z_all], -1)[None].contiguous(), rast, Tr)
    a_ss = RD.dr.antialias((A_[..., 0:1] * is_l).contiguous(), rast, clip, Tr); z_ss = A_[0, ..., 1] * is_l[0, ..., 0]
    zn = Fn.max_pool2d(z_ss[None, None], 5, 1, 2)[0, 0]; z_use = torch.where(z_ss > 0, z_ss, torch.where(zn > 0, zn, torch.full_like(zn, RD.FOCUS)))
    sig_ss = torch.sqrt(RD.defocus_sigma(z_use, RD.FOCUS, RD.APER, view.F) ** 2 + RD.SIG0 ** 2)
    lv = torch.tensor(RD.SIG_LEVELS, device=dev); ls = torch.log(sig_ss.clamp(RD.SIG_LEVELS[0], RD.SIG_LEVELS[-1])); lvl = torch.log(lv)
    i0 = (torch.searchsorted(lvl, ls.contiguous()) - 1).clamp(0, len(RD.SIG_LEVELS) - 2).float(); lo_, hi_ = lvl[i0.long()], lvl[i0.long() + 1]; f = ((ls - lo_) / (hi_ - lo_)).clamp(0, 1)
    a0 = a_ss[0, ..., 0]; Tt = torch.ones(view.h, view.w, device=dev)
    for k in range(len(RD.SIG_LEVELS)):
        wk = torch.where(i0 == k, 1 - f, torch.zeros_like(f)) + torch.where(i0 == k - 1, f, torch.zeros_like(f)); Lk = RD.box(a0 * wk, view.ss)
        if float(Lk.max()) <= 0: continue
        Tt = Tt * (1 - RD.gauss_blur(Lk[None], RD.SIG_LEVELS[k])[0].clamp(0, 0.999))
    return Tt
sl = (slice(VY, VY + VH), slice(VX, VX + VW))
ob = torch.tensor(obs[sl], dtype=torch.float32, device=dev); mk = torch.tensor(mask[sl], dtype=torch.float32, device=dev)
hm = np.zeros(obs.shape, np.uint8); cv2.polylines(hm, [np.round(Pf).astype(np.int32)], False, 1, 13); Bin = Bg.copy(); cc = np.clip(Bg[sl], 0, 255).astype(np.uint8)
Bin[sl] = cv2.inpaint(cc, hm[sl], 6, cv2.INPAINT_TELEA).astype(np.float32) + (Bg[sl] - cc)          # the hair removed from the background
Bl = RD.dec(torch.tensor(Bin[sl], dtype=torch.float32, device=dev))
with torch.no_grad(): T_oth = lash_pv(Rf, view, P_all[torch.tensor(others, device=dev)], R_all[torch.tensor(others, device=dev)], rho_all[torch.tensor(others, device=dev)][:, None].expand(-1, R_all.shape[1]))
def pred(Tsel): T = T_oth * Tsel; return RD.enc(Bl * T + l_lash * (1 - T)), T
with torch.no_grad(): pb, Tb = pred(lash_pv(Rf, view, P0, R0, rho0[:, None].expand_as(R0)))
t_ = torch.linspace(0, 1, P0.shape[1], device=dev); BAS = torch.stack([torch.ones_like(t_), t_, t_ ** 2, t_ ** 3], 1)
def _lo(x): x = min(max(x, 1e-4), 1 - 1e-4); return math.log(x / (1 - x))
Cc = torch.zeros(N, 4, 3, device=dev, requires_grad=True)
WS = torch.stack([torch.full((N,), _lo(0.4 / 0.6), device=dev), torch.full((N,), _lo(0.15 / 0.35), device=dev), torch.zeros(N, device=dev), torch.logit(((1 - rho0).clamp(0.21, 0.79) - 0.2) / 0.6)], 1).clone().requires_grad_(True)
def bio(WS): s_ = torch.sigmoid(WS); return 0.050 + 0.060 * s_[:, 0], 0.50 + 0.35 * s_[:, 1], 0.005 + 0.010 * s_[:, 2], 0.20 + 0.60 * s_[:, 3]
def geom():
    P = P0 + torch.einsum("kb,nbd->nkd", BAS, Cc); w0, fk, wt, Tc = bio(WS); u = ((t_[None] - fk[:, None]) / (1 - fk[:, None])).clamp(0, 1); sm = u * u * (3 - 2 * u)
    w = w0[:, None] + (wt[:, None] - w0[:, None]) * sm; return P, w / 2, (1 - Tc[:, None] ** (w / w0[:, None])).clamp(0, 0.97)
def poly_turn(P):
    d = P[..., 1:, :] - P[..., :-1, :]; a, b = d[..., 1:, :], d[..., :-1, :]; return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1) + 1e-12, (a * b).sum(-1)).sum(-1)
opt = torch.optim.Adam([{"params": [Cc], "lr": 0.01}, {"params": [WS], "lr": 0.05}]); K_TURN = 91.4 / 0.64 ** 2
for it in range(STEPS):
    opt.zero_grad(); P, Rr, r = geom(); p, _ = pred(lash_pv(Rf, view, P, Rr, r)); w0, fk, wt, Tc = bio(WS)
    L = (torch.sqrt(1 + ((p - ob) / SIG_N) ** 2) - 1).mul(mk).sum()
    pr = (((Cc / 0.25) ** 2).sum() * 0.5 + (((torch.log(w0 / 0.078)) / 0.2) ** 2).sum() * 0.5 + (((fk - 0.65) / 0.10) ** 2).sum() * 0.5 + (((wt - 0.010) / 0.004) ** 2).sum() * 0.5
          + (((Tc - 0.39) / 0.06) ** 2).sum() * 0.5 + (K_TURN * torch.relu(poly_turn(P) - 0.36) ** 2).sum() * float(HINGE))
    (L + pr).backward(); opt.step()
    if it % 25 == 0: print(f"step {it}: data {float(L):.0f} prior {float(pr):.1f}", flush=True)
with torch.no_grad(): P, Rr, r = geom(); pa, Ta = pred(lash_pv(Rf, view, P, Rr, r)); w0, fk, wt, Tc = [x.cpu().numpy() for x in bio(WS)]
pb_, pa_, Tb_, Ta_ = [x.cpu().numpy() for x in (pb, pa, Tb, Ta)]
full_b = z["pred"].copy(); full_a = z["pred"].copy(); full_b[sl] = pb_; full_a[sl] = pa_; TbF = np.ones_like(obs); TaF = np.ones_like(obs); TbF[sl] = Tb_; TaF[sl] = Ta_
dn = along(p_none, Pf) - along(obs, Pf); dnb = along(Bin, Pf) - along(obs, Pf)
def score(full, TF):
    dm = along(full, Pf) - along(obs, Pf); return dict(reproduced_fraction=round(1 - dm / dn, 3), gate="PASS" if 1 - dm / dn >= 0.5 else "FAIL", reproduced_vs_own_background=round(1 - dm / dnb, 3),
                                                       lash_cover_along_feature=round(1 - along(TF, Pf), 3), left_unexplained_grey=round(dm, 2))
csl = (slice(CY, CY + CH), slice(CX, CX + CW)); rows_ = slice(CY - VY, CY - VY + CH); cols_ = slice(CX - VX, CX - VX + CW)
mres_b = float(np.sqrt(((obs[sl] - pb_) ** 2 * mask[sl])[rows_, cols_].sum() / mask[sl][rows_, cols_].sum())); mres_a = float(np.sqrt(((obs[sl] - pa_) ** 2 * mask[sl])[rows_, cols_].sum() / mask[sl][rows_, cols_].sum()))
res = dict(feature=F["id"], strands_refined=int(N), steps=STEPS, seconds=round(time.time() - t0, 1), darkening_vs_common_nolash_grey=round(dn, 2),
           before=score(full_b, TbF), after=score(full_a, TaF), crop_rms_before=round(mres_b, 3), crop_rms_after=round(mres_a, 3),
           fitted=dict(root_width_um=[round(float(x) * 1000, 1) for x in w0], uniform_fraction=[round(float(x), 2) for x in fk], tip_width_um=[round(float(x) * 1000, 1) for x in wt],
                       root_transmission=[round(float(x), 2) for x in Tc], centre_line_shift_mm=[round(float(x), 3) for x in (P - P0).norm(dim=-1).mean(1).cpu().numpy()]),
           note="V01 is a held-out SANITY feature: this quick test FITS the f531 pixels of its crop (which contain it): it asks whether the found lash can be morphed to explain it; it is not a held-out test")
qv = view.proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy()[0]; q0v = view.proj(P0.reshape(-1, 3))[0].reshape(P0.shape[0], P0.shape[1], 2).cpu().numpy()[0]
def covg(Q):
    Q = np.concatenate([np.linspace(Q[k], Q[k + 1], 8) for k in range(len(Q) - 1)]); return float((np.min(np.linalg.norm(Pf[:, None] - Q[None], axis=-1), 1) <= 3).mean())
L3 = float((P[0, 1:] - P[0, :-1]).norm(dim=-1).sum()); zc = float(((P[0] - view.C) @ view.fw).mean())
res.update(strand=int(touch[0]), turn_hinge=HINGE, single_strand_coverage_before=round(covg(q0v), 3), single_strand_coverage_after=round(covg(qv), 3), length_mm=round(L3, 2),
           length_before_mm=round(float((P0[0, 1:] - P0[0, :-1]).norm(dim=-1).sum()), 2), turn_rad=round(float(poly_turn(P)[0]), 3), turn_before_rad=round(float(poly_turn(P0)[0]), 3), depth_mm=round(zc, 1),
           background="ens2_s2 B with the hair INPAINTED (Telea, 13 px tube) in the crop")
tagd = f"s{int(touch[0])}_{'hinge' if HINGE else 'nohinge'}"; json.dump(res, open(OUTD + f"diag_{tagd}.json", "w"), indent=1)
ov = bgr(zoom(u8(obs[csl]), 4)).copy(); q = np.round((Pf - [CX, CY]) * 4 + 2).astype(np.int32); cv2.polylines(ov, [q], False, (255, 0, 255), 1, cv2.LINE_AA)
b, a = res["before"], res["after"]
pans = [label(bgr(zoom(u8(obs[csl]), 4)), ["RAW f531 (nothing drawn)"]), label(ov, ["RAW + V01 (magenta)"]),
        label(bgr(zoom(u8(full_b[csl]), 4)), [f"BEFORE: ens2_s2 render", f"{b['gate']} {b['reproduced_fraction'] * 100:.0f} %, lash cover {b['lash_cover_along_feature']:.2f}"], col=(0, 255, 0) if b["gate"] == "PASS" else (0, 0, 255)),
        label(bgr(zoom(u8(full_a[csl]), 4)), [f"AFTER: {N} strands morphed ({STEPS} steps)", f"{a['gate']} {a['reproduced_fraction'] * 100:.0f} %, lash cover {a['lash_cover_along_feature']:.2f}"], col=(0, 255, 0) if a["gate"] == "PASS" else (0, 0, 255)),
        label(bgr(zoom(diff(obs[csl], full_b[csl]), 4)), [f"raw - before (rms {mres_b:.2f})"]), label(bgr(zoom(diff(obs[csl], full_a[csl]), 4)), [f"raw - after (rms {mres_a:.2f})"])]
head = [f"QUICK LOCAL camouflage on V01 (crop x {CX} y {CY} {CW}x{CH}, x4 nearest): the {N} ens2_s2 strands touching it refined {STEPS} Adam steps on f531 in the crop (per lash: root width 50-110 um, uniform then tapered to a 5-15 um tip, darkness from thickness, small shape / depth); background fixed",
        f"V01 darkening {dn:.1f} grey vs the common no-lash fit; reproduced {b['reproduced_fraction'] * 100:.0f} % -> {a['reproduced_fraction'] * 100:.0f} %; lash cover along V01 {b['lash_cover_along_feature']:.2f} -> {a['lash_cover_along_feature']:.2f}; crop rms {mres_b:.2f} -> {mres_a:.2f}",
        "CAVEAT: V01 is a held-out sanity feature and this quick test fits the f531 pixels of its crop: it shows whether the found lash CAN be morphed to explain it, not a held-out result (the full stage scores held-out frames)"]
cv2.imwrite(OUTD + f"diag_{tagd}.png", label(hstack_pad(pans), head + [f"single strand {int(touch[0])}: coverage of V01 {res['single_strand_coverage_before']:.2f} -> {res['single_strand_coverage_after']:.2f}; length {res['length_before_mm']} -> {res['length_mm']} mm; turn {res['turn_before_rad']} -> {res['turn_rad']} rad; turn hinge {HINGE}; background with the hair inpainted"])); print(json.dumps(res), flush=True)
