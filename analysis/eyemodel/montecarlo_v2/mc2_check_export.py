"""Step (i) of montecarlo_v2: verify the Unity export by rendering f531 in BOTH (Unity VirtualCam screenshot vs this nvdiffrast renderer)
and against the real frame. Checks (targets from the coordinator):
  glints   temporal, nasal (main) and medium glint: same detector (rig_refit/unity/glintdet.py) on the real frame, the Unity picture
           and ours; target < 3 px between ours and Unity, and vs real;
  lid edge the lower edge of the lid (head proxy + margin strip) per column in our render vs the strongest dark->bright step within
           +-15 px of it in the Unity picture, and the measured f531 border (the strip was built from it);
  iris     limbus and pupil: our rendered iris / pupil outline vs the Unity picture's (edge positions along rays from the pupil centre).
Unity picture -> picture px: x_pic = 1450 - x_unity (RigRefitDemo.cs).
Outputs: montecarlo_v2/step1/ (check.json, renders .npy) for mc2_figs.py step1."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("step1 export check")
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rig_refit", "unity"))
import glintdet as GD
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
OUT = DA.OUT + "step1/"; os.makedirs(OUT, exist_ok=True)
REAL = dict(T=(1450 - 1156.63, 548.98), N=(1450 - 677.45, 520.0), M=(1450 - 771.88, 534.53))   # GLINT_CHECK_BN.json real glints (Unity-mirrored px) -> picture px
def log(*a): print(time.strftime("%X"), *a, flush=True)

def main():
    sc = SC.Scene(); open(OUT + "scene_summary.txt", "w").write(sc.summary()); log(sc.summary())
    roles = ("head", "margin", "sclera", "iris", "lashes_unity")
    R = RD.Renderer(sc, occluder_roles=roles)
    # full frame in 4 horizontal strips (VRAM), ss 2
    lin = np.zeros((SC.H, SC.W), np.float32); role = np.zeros((SC.H, SC.W), np.int16); zmap = np.zeros((SC.H, SC.W), np.float32)
    for y0 in range(0, SC.H, 270):
        v = RD.View(sc.cam, 0, y0, SC.W, 270, ss=2)
        with torch.no_grad():
            L, rl, _ = R.preview(v, albedo=dict(head=0.55, margin=0.5, sclera=0.6, iris=0.22, lashes_unity=0.03))
            gb = R.gbuffer(v); z = RD.box(((gb["pos"] - v.C) @ v.fw) * (gb["role"] >= 0), v.ss)
        lin[y0:y0 + 270] = L.cpu().numpy(); role[y0:y0 + 270] = rl.cpu().numpy(); zmap[y0:y0 + 270] = z.cpu().numpy()
        del gb; mc2_gpu.guard("strip")
    np.save(OUT + "ours_lin.npy", lin); np.save(OUT + "ours_role.npy", role); np.save(OUT + "ours_depth.npy", zmap)
    # exposure: match the median skin grey of the real frame
    real, _ = DA.frame(DA.F531); skin = role == roles.index("head")
    k = np.median(DA.dec(real[skin]) if hasattr(DA, "dec") else ((real[skin] - 14) / 241).clip(1e-4) ** (1 / 0.45)) / max(np.median(lin[skin]), 1e-9)
    ours = (14 + 241 * np.clip(lin * k, 1e-6, None) ** 0.45).clip(0, 255).astype(np.float32)
    ours[role == -1] = 0
    cv2.imwrite(OUT + "ours_f531.png", ours.clip(0, 255).astype(np.uint8))
    # Unity side: the VirtualCam render of the same rig state (rig_refit + cornea BN + LashLightDemo f531, 2026-12-23 22:00,
    # RIG_REFIT/UNITY_CHECK/unity_bn.png): the fresh screenshot of the saved scene could not be taken (Editor crash at start-up 04:25)
    UNI = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/unity_bn.png"
    uni = cv2.imread(UNI, 0); uni = np.ascontiguousarray(uni[:, ::-1]).astype(np.float32); uni_nl = uni; res_src = UNI
    res = dict(exposure_scale=float(k), unity_picture=res_src)
    # ---- glints
    G = {}
    for nm, img in (("real", real), ("unity", uni_nl if uni_nl is not None else uni), ("ours", ours)):
        if img is None: continue
        G[nm] = dict(T=GD.main_glint(img, REAL["T"]), N=GD.main_glint(img, REAL["N"]), M=GD.medium_glint(img, REAL["M"]))
    res["glints"] = {nm: {g: [round(d["x"], 2), round(d["y"], 2)] for g, d in v.items()} for nm, v in G.items()}
    def dist(a, b, g): return float(np.hypot(G[a][g]["x"] - G[b][g]["x"], G[a][g]["y"] - G[b][g]["y"]))
    res["glint_err_px"] = {f"{a}-{b}": {g: round(dist(a, b, g), 2) for g in "TNM"} for a, b in (("ours", "unity"), ("ours", "real"), ("unity", "real")) if a in G and b in G}
    # ---- lid edge: lowest lid (head / margin) pixel above the eye per column in ours
    lid = np.isin(role, [roles.index("head"), roles.index("margin")]); eye = np.isin(role, [roles.index(r) for r in ("sclera", "iris")])
    edge = np.full(SC.W, np.nan)
    for x in range(SC.W):
        col = lid[:, x] & ~eye[:, x]; e = np.nonzero(eye[:, x])[0]
        if len(e) == 0: continue
        top = e.min(); above = np.nonzero(col[:top + 1])[0]
        if len(above): edge[x] = above.max() + 0.5
    b531 = DA.border531()
    def step_edge(img, ref, win=15):
        out = np.full(SC.W, np.nan); g = cv2.GaussianBlur(img, (0, 0), 1.0); gy = np.diff(g, axis=0)
        for x in range(SC.W):
            if not np.isfinite(ref[x]): continue
            y0 = int(max(1, ref[x] - win)); y1 = int(min(SC.H - 2, ref[x] + win)); s = gy[y0:y1, x]
            if len(s): out[x] = y0 + int(np.argmax(s)) + 0.5            # dark (lid margin) -> bright (eye): largest +step
        return out
    ok = np.isfinite(edge) & (np.abs(np.arange(SC.W) - DA.CX531_PIC) < 400)
    res["lid_edge"] = dict(n_cols=int(ok.sum()), ours_vs_border_median_px=float(np.nanmedian(np.abs(edge - b531)[ok])),
                           ours_vs_border_p90_px=float(np.nanpercentile(np.abs(edge - b531)[ok], 90)))
    if uni_nl is not None:
        ue = step_edge(uni_nl, edge); res["lid_edge"].update(unity_vs_ours_median_px=float(np.nanmedian(np.abs(ue - edge)[ok])), unity_vs_ours_p90_px=float(np.nanpercentile(np.abs(ue - edge)[ok], 90)))
    re_ = step_edge(real, edge); res["lid_edge"].update(real_vs_ours_median_px=float(np.nanmedian(np.abs(re_ - edge)[ok])), real_vs_ours_p90_px=float(np.nanpercentile(np.abs(re_ - edge)[ok], 90)))
    np.save(OUT + "lid_edge.npy", np.stack([edge, b531, step_edge(uni_nl, edge) if uni_nl is not None else np.full(SC.W, np.nan), re_]))
    # ---- iris / pupil: radial edge profiles from the pupil centre (real pupil centre), lower half (not lid-covered)
    cx, cy = DA.CX531_PIC, 507.85
    def radial(img, rmin, rmax, sign):
        out = []
        for a in np.radians(np.arange(20, 161, 5)):                 # downward rays (picture y down)
            r = np.arange(rmin, rmax, 0.5); xs = cx + r * np.cos(a); ys = cy + r * np.sin(a)
            v = cv2.remap(cv2.GaussianBlur(img, (0, 0), 1.2), xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
            d = np.diff(v) * sign; out.append(float(r[int(np.argmax(d))] + 0.25))
        return np.array(out)
    iris_role = (role == roles.index("iris")).astype(np.float32)
    rad = {}
    for nm, img in (("ours", ours), ("unity", uni_nl), ("real", real)):
        if img is None: continue
        rad[nm] = dict(pupil=radial(img, 120, 260, +1), limbus=radial(img, 280, 420, +1))
    rad["ours_mesh"] = dict(pupil=radial(iris_role * 255, 120, 260, +1), limbus=radial(iris_role * 255, 280, 420, -1))
    res["iris"] = {f"{a}-{b}": {e: round(float(np.median(np.abs(rad[a][e] - rad[b][e]))), 2) for e in ("pupil", "limbus")} for a, b in (("ours", "unity"), ("ours", "real"), ("unity", "real")) if a in rad and b in rad}
    res["iris_radius_median_px"] = {nm: {e: round(float(np.median(v[e])), 1) for e in v} for nm, v in rad.items()}
    json.dump(res, open(OUT + "check.json", "w"), indent=1); log(json.dumps(res, indent=1))

if __name__ == "__main__": main()
