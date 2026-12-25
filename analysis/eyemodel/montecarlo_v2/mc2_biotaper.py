"""ens2_s2 EXACTLY as fitted (centre lines, its own background), only the lash CROSS-SECTION replaced by the biology shape (coordinator /
Valentin 2026-12-25, EYELASH_BIOLOGY/README.md): root width 75 um, uniform to 65 % of the length, then a smoothstep taper to 8 um at the tip;
darkness from the local thickness (Beer-Lambert) with 40 % NIR transmission through the root centre: rho(t) = 1 - 0.40 ^ (w(t) / w0).
No optimisation: one render of f531 (the same nvdiffrast renderer, occluders, measured optics 81.7 / 0.5 / PSF 1.06), saved in the closed.npz
format for mc2_sanity_current.py (-> REVIEW/SANITY_gate_biotaper.png / .json)."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("ens2_s2 biology taper render")
import numpy as np, torch, torch.nn.functional as Fn
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06; dev = RD.dev
W0, FK, WT, TC = 0.075, 0.65, 0.008, 0.40
def lash_pv(R, view, P, Rad, rho_pv, sides=6):
    """mc2_render.Renderer.lash_layers with a PER-VERTEX darkness (N, K); otherwise identical"""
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
z = np.load(DA.OUT + "step4/ens2_s2/joint.npz", allow_pickle=True); P = torch.tensor(z["P3"], dtype=torch.float32, device=dev); l = float(z["l_m"])
t = torch.linspace(0, 1, P.shape[1], device=dev); u = ((t - FK) / (1 - FK)).clamp(0, 1); w = W0 + (WT - W0) * u * u * (3 - 2 * u)
Rad = (w / 2)[None].expand(len(P), -1).contiguous(); rho = (1 - TC ** (w / W0))[None].expand(len(P), -1).contiguous()
scene = SC.Scene(); Rf = RD.Renderer(scene); tiles = DA.tiles(); T = np.ones(z["obs"].shape, np.float32)
with torch.no_grad():
    for (nm, x0, y0, w_, h, (c0, c1)) in tiles:
        Tk = lash_pv(Rf, RD.View(scene.cam, x0, y0, w_, h, ss=3), P, Rad, rho).cpu().numpy(); T[y0:y0 + h, c0:c1] = Tk[:, c0 - x0:c1 - x0]
Bl = RD.dec(torch.tensor(z["B"], dtype=torch.float32)).numpy(); pred = (RD.BLACK + RD.SPAN * np.clip(Bl * T + l * (1 - T), 1e-6, None) ** RD.GAM).astype(np.float32)
mk = z["mask"] > 0; rms = [float(np.sqrt((((z["obs"] - p_) ** 2) * mk * (DA.third_of_col(np.arange(z["obs"].shape[1]))[None] == k)).sum() / (mk * (DA.third_of_col(np.arange(z["obs"].shape[1]))[None] == k)).sum())) for k in range(3) for p_ in [pred]]
rms0 = [float(np.sqrt((((z["obs"] - z["pred"]) ** 2) * mk * (DA.third_of_col(np.arange(z["obs"].shape[1]))[None] == k)).sum() / (mk * (DA.third_of_col(np.arange(z["obs"].shape[1]))[None] == k)).sum())) for k in range(3)]
OUT = DA.OUT + "step4/ens2_s2_biotaper/"; os.makedirs(OUT, exist_ok=True)
np.savez_compressed(OUT + "closed.npz", P3=z["P3"], f531_obs=z["obs"], f531_pred=pred, f531_T=T, f531_B=z["B"], l_m=l, rho=rho[:, 0].cpu().numpy(), w_profile_mm=w.cpu().numpy())
json.dump(dict(source="step4/ens2_s2/joint.npz (centre lines + its own background, unchanged)", root_width_mm=W0, uniform_fraction=FK, tip_width_mm=WT, root_transmission=TC,
               f531_rms_TCN_biotaper=rms, f531_rms_TCN_ens2_s2_original=rms0, note="train frame f531, its own background (not refitted): a render comparison, not a held-out score"), open(OUT + "biotaper.json", "w"), indent=1)
print("f531 rms T/C/N: original", [round(x, 3) for x in rms0], "biotaper", [round(x, 3) for x in rms], flush=True)
