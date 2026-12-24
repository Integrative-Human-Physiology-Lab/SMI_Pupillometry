"""Validation of the fast lash renderer on BN f531 (SHADER_RENDER/RESULTS.md).
  prep (CPU):  v1's f531 view and its fitted anchors (montecarlo/REVIEW/a_f531: darkness / width / hair grey fitted), v1's own
               render and per-third rms (reference), the StaticViews (data background = v1's background upsampled to full res; model
               background with glints), saved to SHADER_RENDER/views/.
  gpu:         (takes TOOLS/GPU_LOCK) render with the shader renderer: (a) vs v1 (same lashes, same background, shadows off: the
               renderers must agree) and vs v2 (nvdiffrast tube layers: transmission maps); (b) glint positions of the model render
               vs real; (c) per-third rms vs the raw band (v1 numbers 11.45 / 4.41 / 7.94), with and without LED shadows / bites;
               (d) speed: full renders / s and single-lash proposals / s for ~150 lashes; the side-by-side picture.
usage: sr_validate.py prep | gpu"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"; os.makedirs(OUT + "views", exist_ok=True)
MC = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo"
BAND = dict(x0=0, y0=32, w=1451, h=352)          # full picture px; covers v1's three A crops (half px y 23..185 -> full 46..370)
CROPS_HALF = {"nasal": (471, 60), "central": (197, 23), "temporal": (0, 85)}   # v1 A crops (x0, y0), 150 x 100 half px

def prep():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; sys.path.insert(0, MC)
    import torch, cv2
    import mc_geom as MG, mc_render as MR, mc_views as MV
    MG.FOCUS, MG.APER = 73.0, 3.2
    v = MV.load_view("f531"); TRB = json.load(open(MG.OUT + "runs/cpuB_s3/trace.json"))
    A_ = MG.anchors(); RL = MG.RootLine(A_); z = np.load(MG.OUT + "REVIEW/a_f531/anchors_f531_fit.npz"); M = torch.as_tensor(z["marks"], dtype=torch.float32); lg = float(z["l_grey"])
    VS = MR.ViewSet([v], sigma_n=TRB["sigma_n"], ll_scale=TRB["ll_scale"], l_lash_grey=lg)
    with torch.no_grad(): VS.rebuild(RL, M); pred = VS.predict(0); P, wv = MG.lash_curves(RL, M)
    obs = v["obs"]; rms = {k: float(np.sqrt(np.mean((obs[y:y + 100, x:x + 150] - pred[y:y + 100, x:x + 150]) ** 2))) for k, (x, y) in CROPS_HALF.items()}
    print("v1 reference (fitted anchors, l_grey %.0f): rms %s, f531 ll %.1f" % (lg, {k: round(r, 2) for k, r in rms.items()}, VS.total_ll()), flush=True)
    # v1 camera vs the export camera (mc2_scene): projection difference of the lash points
    import eyeoptics as EO
    sc = EO.SC.Scene(); q1 = MG.Cam(MG.REF_T).proj(P)[0].numpy(); q2, _ = sc.cam.proj(P.numpy().astype(float)); dproj = float(np.abs(q1 - q2).max())
    print("v1 camera vs export camera: max |dq| %.3f px" % dproj, flush=True)
    np.savez(OUT + "views/f531_lashes_v1fit.npz", P=P.numpy(), wv=wv.numpy(), rho=M[:, 7].numpy(), marks=M.numpy(), l_grey=lg, v1_pred_half=pred, v1_rms=json.dumps(rms),
             v1_ll=VS.total_ll(), sigma_n=TRB["sigma_n"], ll_scale=TRB["ll_scale"], cam_diff_px=dproj)
    # full-res data background: v1's half-res background (linear) upsampled (half px j covers full px 2j, 2j+1)
    bg = cv2.resize(v["bg"].astype(np.float32), (v["bg"].shape[1] * 2, v["bg"].shape[0] * 2), interpolation=cv2.INTER_LINEAR)[:, :1451]
    mk = cv2.resize(v["mask"].astype(np.float32), (v["mask"].shape[1] * 2, v["mask"].shape[0] * 2), interpolation=cv2.INTER_NEAREST)[:, :1451]
    raw = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    b = BAND; sl = (slice(b["y0"], b["y0"] + b["h"]), slice(b["x0"], b["x0"] + b["w"]))
    import sr_static as SS
    t = time.time(); d = SS.build(sc, **b, bg_lin=bg[sl], obs=raw[sl], mask=mk[sl], name="f531_data"); print("static (data bg) %.0f s" % (time.time() - t), flush=True)
    np.savez_compressed(OUT + "views/f531_data.npz", **{k: np.asarray(x) for k, x in d.items()})
    t = time.time(); d = SS.build(sc, **b, obs=raw[sl], mask=mk[sl], model_bg=True, glints=True, target=raw[sl], name="f531_model"); print("static (model bg + glints) %.0f s" % (time.time() - t), "albedo", d["albedo"], flush=True)
    np.savez_compressed(OUT + "views/f531_model.npz", **{k: np.asarray(x) for k, x in d.items()})

def gpu():
    import sr_gpu; sr_gpu.acquire("validate")
    import torch, cv2, sr_lash as SL
    dev = torch.device("cuda"); Z = np.load(OUT + "views/f531_lashes_v1fit.npz"); res = {}
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    lashes = dict(P=T(Z["P"]), wv=T(Z["wv"]), rho=T(Z["rho"]))
    def load(nm):
        z = np.load(OUT + f"views/{nm}.npz", allow_pickle=False); d = {k: z[k] for k in z.files}
        for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
        d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d["name"]); return SL.StaticView(d, "cuda"), d
    Vd, dd = load("f531_data"); b = BAND
    # v1's camera exactly (geom_bn C_REF - REF_T; the export camera differs by <= 0.55 px on the lashes), for an apples-to-apples (a)
    sys.path.insert(0, MC); import mc_geom as MG
    Vd.cam = SL.Cam(MG.G.C_REF - MG.REF_T, MG.G.Fw, MG.G.Up, MG.F_PX, dev)
    def half(img):           # full-res band -> v1 half-res grid (half px j <- full 2j, 2j+1), on the band's rows
        full = np.full((1080, 1452), np.nan, np.float32); full[b["y0"]:b["y0"] + b["h"], :1451] = img; full[:, 1451] = full[:, 1450]
        return full.reshape(540, 2, 726, 2).mean((1, 3))
    v1p = Z["v1_pred_half"]
    raw = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    obs_half = np.concatenate([raw, raw[:, -1:]], 1).reshape(540, 2, 726, 2).mean((1, 3))
    def crop_rms(pred_half, ref):
        return {k: float(np.sqrt(np.nanmean((ref[y:y + 100, x:x + 150] - pred_half[y:y + 100, x:x + 150]) ** 2))) for k, (x, y) in CROPS_HALF.items()}
    out = {}
    sig0 = Vd.sig_rcv
    for tag, sh, gb, occ, srcv in (("v1_equivalent", False, False, False, sig0), ("no_shadows", False, False, True, sig0), ("shadows", True, False, True, sig0),
                                   ("shadows_sss30", True, False, True, 30.0)):
        Vd.sig_rcv = srcv
        R = SL.LashRenderer(Vd, l_lash_grey=float(Z["l_grey"]), shadows=sh, glint_bites=gb, sigma_n=float(Z["sigma_n"]), ll_scale=float(Z["ll_scale"]), occlusion=occ)
        with torch.no_grad(): img = R.render(lashes).cpu().numpy()
        hp = half(img); out[tag] = dict(rms_vs_raw=crop_rms(hp, obs_half), rms_vs_v1_render=crop_rms(hp, v1p), ll_full_res=R.loglik(lashes))
        np.save(OUT + f"_scratch/render_{tag}.npy", img); print(tag, json.dumps(out[tag]), flush=True)
    Vd.sig_rcv = sig0
    out["v1_reference"] = dict(rms_vs_raw=json.loads(str(Z["v1_rms"])), rms_v1_own_obs=json.loads(str(Z["v1_rms"])))
    out["v1_obs_check"] = crop_rms(v1p, obs_half)          # v1's prediction vs MY half-res of the raw (must equal v1_rms)
    res["appearance"] = out
    # ---- (b) glints of the model render vs real
    Vm, dm = load("f531_model")
    Rm = SL.LashRenderer(Vm, l_lash_grey=float(Z["l_grey"]), shadows=True, glint_bites=True)
    with torch.no_grad(): imgm = Rm.render(lashes).cpu().numpy(); imgm0 = SL.enc(Vm.B + Vm.G.sum(0)).cpu().numpy()
    np.save(OUT + "_scratch/render_model.npy", imgm); np.save(OUT + "_scratch/render_model_nolash.npy", imgm0)
    json.dump(res, open(OUT + "_scratch/validate_gpu.json", "w"), indent=1)
    print("done", flush=True)

if __name__ == "__main__":
    {"prep": prep, "gpu": gpu}[sys.argv[1]]()
