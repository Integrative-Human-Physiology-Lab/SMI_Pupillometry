"""Step 4: validation by prediction (no hand ground truth). For each held-out frame every predictor gets the SAME test-time fit:
its own pose refinement (closed frames: dphi, roll, dx, dy on top of the cl7 pose; f531: a full rigid pose rx, ry, rz, t, started
from the cl8 registration) + a 3 x 3 gain field (+ for f531 a coarse background, for the volume predictors only - the image
predictors carry their own shading); 150 Adam steps on that frame's pixels. Scored on the frame's mask (closed: below the margin
- 25 px; f531: the lash band border - 280 .. + 25 px), glints excluded:
  hp_r : fine-structure correlation (image minus mask-normalised Gaussian sigma 6 px; blur_model), and RMSE (grey).
Predictors:
  V      the lid-frame volume (K shells) fitted on closed + opening frames (cl10)
  V1     the same fit with ONE shell (d 3 mm): no depth
  rigid  2D-rigid: the closed reference frame 63000 (closed targets) / the open reference O (f531) mapped through the lid
         motion as if all its content sat on the lid-skin shell (blur_model's baseline a)
  strands the detector's v6.1 f531 lash strands (curated edits excluded), drawn as opacity (width = their FWHM, darkness from
         the detector) on one shell (d 3 mm) after the cl8 registration f531 -> O, moved rigidly with the lid (closed targets only;
         for f531 they are the target's own detection)
  static the reference frame itself, not moved
usage: cl12_eval.py VOLNAME [VOL1NAME]"""
import sys, os, json, time, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_tomo import *; import gpu_lock
from cl_margin import margin
VN = sys.argv[1]; V1N = sys.argv[2] if len(sys.argv) > 2 else None
W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0]); frame = lambda g: clean(np.array(W[g - w0]), 1)
cp = np.load(OUT + "pose/C1_closedM.npz"); cidx = {int(g): i for i, g in enumerate(cp["frames"])}; cP = cp["pose"]
ORF = np.load(OUT + "O_ref.npz"); bo = ORF["border"]; Mf2o = ORF["M_f531_to_O"]
def load_vol(nm):
    z = np.load(OUT + f"tomo/{nm}.npz", allow_pickle=True); v = Volume(list(z["depths"]), ybox=tuple(z["ybox"]))
    with torch.no_grad():
        a = np.clip(z["alpha"].astype(np.float32), 1e-6, 1 - 1e-6); v.theta.copy_(T32(np.log(a / (1 - a)))[None]); v.l_lash.copy_(torch.tensor(float(np.log(z["l_lash"]))))
    v.theta.requires_grad_(False); v.l_lash.requires_grad_(False); return v, z      # alpha saved already includes the support
VOL, ZV = load_vol(VN); YC0 = int(ZV["YC0"]); TCO = ZV["tco"]; sets = json.loads(str(ZV["sets"]))
VOL1 = load_vol(V1N) if V1N else None
BC = T32(ZV["bgc"])
X = np.arange(WP)
def Rco(t): return Rz(T32(t[2]) * D2R) @ Ry(T32(t[1]) * D2R) @ Rx(T32(t[0]) * D2R)
def closed_pose(g, ref):
    """pose of closed frame g: cl7 pose (relative to the closed reference) o T_CO (from the volume fit ref)"""
    p = cP[cidx[g]]; Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); tt = T32([p[2], p[3], 0.0]); t = ref["tco"]
    return Rt @ Rco(t), Rt @ T32(t[3:6]) + tt
def mask_closed(g):
    xs, y, _, _ = margin(g.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5
    yy = np.arange(YC0, HP)[:, None]; m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None]; return m & ~glint_mask(g[YC0:])
def warp_image(src_lin, Rs, ts, Rt_, tt_, box, r=13.36):
    """image predictor: target pixel -> lid-frame point on the shell r (target pose) -> source pixel (source pose) -> sample"""
    x0, x1, y0, y1 = box
    qy, qx = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32), torch.arange(x0, x1, device=dev, dtype=torch.float32), indexing="ij")
    d = ray(qx, qy); o = Rt_.T @ (C0 - tt_); dl = d @ Rt_; b = (dl * o).sum(-1); disc = b * b - ((o * o).sum() - r * r)
    s = -b - torch.sqrt(torch.clamp(disc, min=1e-6)); Xl = o + dl * s[..., None]; Xs = Xl @ Rs.T + ts
    u, v, _ = proj(Xs); H, Wd = src_lin.shape[-2:]
    g = torch.stack([u / (Wd - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)
    return Fn.grid_sample(src_lin[None, None], g[None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
def strands_volume():
    """detector v6.1 lashes (detector_cls, curated edits excluded) -> one-shell opacity map in O picture px"""
    d = json.load(open(DET + "BN_f531_lashes.json")); A = np.zeros((640, WP), np.float32)
    for l in d["lashes"] + d.get("lashes_defocused", []):
        if l.get("detector_cls", l["cls"]) not in ("lash", "lash_defocused") and l["cls"] != "lash_defocused": continue
        p = np.array(l["points_picture_px"] if not isinstance(l["points_picture_px"], str) else json.loads(l["points_picture_px"]), float)
        w = np.array(l["width_px"] if not isinstance(l["width_px"], str) else json.loads(l["width_px"]), float)
        dk = np.array(l["darkness_grey"] if not isinstance(l["darkness_grey"], str) else json.loads(l["darkness_grey"]), float)
        q = np.c_[p, np.ones(len(p))] @ Mf2o.T
        for (x, y), ww, dd in zip(q, np.nan_to_num(w, nan=6), np.nan_to_num(dk, nan=15)):
            if 0 <= y < 640: cv2.circle(A, (int(round(x)), int(round(y))), max(1, int(round(ww / 2))), float(np.clip(dd / 60.0, 0.05, 0.8)), -1)
    v = Volume([3.0], ybox=(0, 640))
    with torch.no_grad(): a = np.clip(A, 1e-5, 0.95); v.theta.copy_(T32(np.log(a / (1 - a)))[None, None])
    v.theta.requires_grad_(False); v.l_lash.requires_grad_(False); return v
def fit_and_score(kind, render_fn, obs, mask, iters=150, extra=()):
    """render_fn(dpose, bias) -> grey; dpose (6): drx, dry, drz (deg), dtx, dty, dtz (mm) applied on the target side"""
    dpose = torch.zeros(6, device=dev, requires_grad=True); bias = torch.zeros(3, 3, device=dev, requires_grad=True)
    ps = [dpose, bias] + list(extra); opt = torch.optim.Adam([dict(params=[dpose], lr=0.02), dict(params=[bias] + list(extra), lr=0.02)])
    o = T32(obs); m = T32(mask)
    for _ in range(iters):
        opt.zero_grad(); p = render_fn(dpose, bias); l = ((torch.sqrt((p - o) ** 2 + 4) - 2) * m).sum() / m.sum() + 0.1 * (dpose[:3] ** 2).sum() + 1.0 * (dpose[3:] ** 2).sum()
        l.backward(); opt.step()
    with torch.no_grad(): p = render_fn(dpose, bias).cpu().numpy()
    return dict(hp_r=hp_corr(p, obs, mask), rmse=float(np.sqrt(np.mean((p - obs)[mask] ** 2))), dpose=dpose.detach().cpu().numpy().round(3).tolist()), p
def apply(Rm, tv, dpose):
    Rd = Rz(dpose[2] * D2R) @ Ry(dpose[1] * D2R) @ Rx(dpose[0] * D2R); return Rd @ Rm, Rd @ tv + dpose[3:6]
def main():
    gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl12 eval " + VN)
    SV = strands_volume(); ref_g = 63000; ref_img = frame(ref_g); ref_lin = T32(dec(ref_img))
    Rr, tr = closed_pose(ref_g, ZV)
    targets = [("closed_held", g) for g in sets["closed_held"][::3]] + [("creep_held", g) for g in sets["creep_held"]]
    res = []; keep = {}
    for kind, g in targets:
        im = frame(g); m = mask_closed(im); obs = im[YC0:]; box = (0, WP, YC0, HP)
        if m.sum() < 2000: continue
        R0, t0 = closed_pose(g, ZV); row = dict(set=kind, frame=int(g), cl7_dphi=float(cP[cidx[g]][0]), cl7_dy=float(cP[cidx[g]][3]))
        for nm, vol in (("V", VOL), ("V1", VOL1[0] if VOL1 else None), ("strands", SV)):
            if vol is None: continue
            BCv = BC if nm != "V1" else T32(VOL1[1]["bgc"])
            if nm == "V1": R0_, t0_ = closed_pose(g, VOL1[1])
            else: R0_, t0_ = R0, t0
            f = lambda dp, b, vol=vol, R0_=R0_, t0_=t0_, BCv=BCv: render(vol, *apply(R0_, t0_, dp), box, BCv, b)[0]
            row[nm], p = fit_and_score(nm, f, obs, m)
            if g in (sets["creep_held"][0], sets["creep_held"][len(sets["creep_held"]) // 2], sets["closed_held"][0]): keep[f"{g}_{nm}"] = p
        f = lambda dp, b: enc(warp_image(ref_lin, Rr, tr, *apply(R0, t0, dp), box) * torch.exp(Fn.interpolate(b[None, None], size=(HP - YC0, WP), mode="bilinear", align_corners=True)[0, 0]))
        row["rigid"], p = fit_and_score("rigid", f, obs, m)
        row["static"] = dict(hp_r=hp_corr(ref_img[YC0:], obs, m), rmse=float(np.sqrt(np.mean((ref_img[YC0:] - obs)[m] ** 2))))
        res.append(row); keep[f"{g}_obs"] = obs
        print(kind, g, {k: round(row[k]["hp_r"], 3) for k in ("V", "V1", "strands", "rigid", "static") if k in row}, flush=True)
    # ---------------- f531
    S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))[:600]
    fb = np.load(FULLREC + "f531_border.npy"); yy = np.arange(600)[:, None]; mf = (yy > fb[None] - 280) & (yy < fb[None] + 25) & ~glint_mask(S)
    # initial f531 pose relative to O: the cl8 registration is a pure translation + shear; dy = M[1, 2] px -> lid angle ~ dy / 15.5
    rx0 = -float(Mf2o[1, 2]) / 15.5; box = (0, WP, 0, 600); f531 = dict()
    O_lin = T32(dec(ORF["O"]))
    for nm, vol in (("V", VOL), ("V1", VOL1[0] if VOL1 else None)):
        if vol is None: continue
        bg = CoarseBG(lashfree(S)); base = Rx(T32(rx0) * D2R)
        fn = lambda dp, b, vol=vol: render(vol, *apply(base, T32([0, 0, 0]), dp), box, bg(), b)[0]
        f531[nm], p = fit_and_score(nm, fn, S, mf, iters=300, extra=tuple(bg.parameters())); keep[f"f531_{nm}"] = p
    base = Rx(T32(rx0) * D2R); I3 = torch.eye(3, device=dev); z3 = T32([0, 0, 0])
    fn = lambda dp, b: enc(warp_image(O_lin[:640] if False else O_lin, I3, z3, *apply(base, z3, dp), box) * torch.exp(Fn.interpolate(b[None, None], size=(600, WP), mode="bilinear", align_corners=True)[0, 0]))
    f531["rigid"], p = fit_and_score("rigid", fn, S, mf, iters=300); keep["f531_rigid"] = p
    f531["static"] = dict(hp_r=hp_corr(ORF["O"][:600], S, mf), rmse=float(np.sqrt(np.mean((ORF["O"][:600] - S)[mf] ** 2))))
    keep["f531_obs"] = S; print("f531", {k: round(v["hp_r"], 3) for k, v in f531.items()}, flush=True)
    summ = {}
    for kind in ("closed_held", "creep_held"):
        rr = [r for r in res if r["set"] == kind]
        summ[kind] = {nm: dict(n=len(rr), hp_r_median=float(np.median([r[nm]["hp_r"] for r in rr if nm in r])), rmse_median=float(np.median([r[nm]["rmse"] for r in rr if nm in r])))
                      for nm in ("V", "V1", "strands", "rigid", "static") if any(nm in r for r in rr)}
    json.dump(dict(note=__doc__, volume=VN, volume_1shell=V1N, frames=res, summary=summ, f531=f531), open(OUT + f"tomo/eval_{VN}.json", "w"), indent=1)
    np.savez_compressed(OUT + f"tomo/eval_{VN}_pred.npz", **keep)
    print(json.dumps(summ, indent=1)); print("f531", json.dumps(f531, indent=1))
if __name__ == "__main__":
    main()
