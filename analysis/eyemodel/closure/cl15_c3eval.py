"""Step 4b: REPEATABILITY across closures. The lid-frame volume fitted on closure C1 (7:21-7:49) predicts the closed view of an
independent closure, C3 (part 1 9:30, 10.9 s; the 17:14-17:36 window has no closure > 0.2 s, only blinks and partial closures).
C3 poses: cl7 on C3 (closed reference 66650; only frames with margin residual < 3 px: 84 of 318) composed with C3's own margin
fit to C1's O (cl9 C3: rx -53.9 deg vs -50.2 for C1). Every predictor gets the same per-frame test-time fit as cl12 (6-dof pose +
3 x 3 gain, 150 steps). Background behind the hanging fringe for the volume predictors: C3's own camera-fixed 85th percentile
over its sharp closed frames (static lower lid / lashes only). Baselines: 'rigid' = C1's closed reference frame 63000 mapped
through the lid motion at the skin shell; 'static' = that frame unmoved. usage: cl15_c3eval.py VOL VOL1"""
import sys, os, json, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl12_eval as E
from cl_tomo import *
from cl_margin import margin
W3 = np.load(OUT + "windows/C3.npy", mmap_mode="r"); w3 = int(np.load(OUT + "windows/C3_frames.npy")[0]); fr3 = lambda g: clean(np.array(W3[g - w3]), 1)
c3 = np.load(OUT + "pose/C3_closedM.npz"); f3, P3, R3_ = c3["frames"], c3["pose"], c3["resid"]; T3 = json.load(open(OUT + "pose/C3_TCO.json"))["rot_deg"]
dp = np.abs(np.diff(P3[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]
good = [i for i in range(len(f3)) if R3_[i] < 3 and sp[i] < 0.5 and np.all(np.isfinite(P3[i]))]
Y3 = int(np.nanmin(c3["ref_margin"][:, 1]) - 60); X = np.arange(WP)
B3 = dec(np.percentile(np.stack([fr3(int(f3[i]))[Y3:] for i in good]), 85, axis=0))
def pose3(i):
    p = P3[i]; Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); tt = T32([p[2], p[3], 0.0]); return Rt @ (Rz(T32(T3["rz"]) * D2R) @ Ry(T32(T3["ry"]) * D2R) @ Rx(T32(T3["rx"]) * D2R)), tt
def mask3(g):
    xs, y, _, _ = margin(g.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5
    yy = np.arange(Y3, HP)[:, None]; m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None]; return m & ~glint_mask(g[Y3:])
def main():
    E.gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl15 C3 repeatability")
    ref_lin = T32(dec(E.frame(63000))); Rr, tr = E.closed_pose(63000, E.ZV); BC3 = T32(B3); rows = []; keep = {}
    for i in good[::4]:
        g = int(f3[i]); im = fr3(g); m = mask3(im); obs = im[Y3:]; box = (0, WP, Y3, HP)
        if m.sum() < 2000: continue
        R0, t0 = pose3(i); row = dict(frame=g)
        for nm, vol in (("V", E.VOL), ("V1", E.VOL1[0] if E.VOL1 else None)):
            if vol is None: continue
            f = lambda dp_, b, vol=vol: render(vol, *E.apply(R0, t0, dp_), box, BC3, b)[0]
            row[nm], p = E.fit_and_score(nm, f, obs, m)
            if len(rows) == 2: keep[f"{g}_{nm}"] = p
        f = lambda dp_, b: enc(E.warp_image(ref_lin, Rr, tr, *E.apply(R0, t0, dp_), box) * torch.exp(Fn.interpolate(b[None, None], size=(HP - Y3, WP), mode="bilinear", align_corners=True)[0, 0]))
        row["rigid"], p = E.fit_and_score("rigid", f, obs, m)
        ref_img = E.frame(63000)[Y3:]; row["static"] = dict(hp_r=hp_corr(ref_img, obs, m), rmse=float(np.sqrt(np.mean((ref_img - obs)[m] ** 2))))
        if len(rows) == 2: keep[f"{g}_obs"] = obs; keep[f"{g}_rigid"] = p
        rows.append(row); print(g, {k: round(row[k]["hp_r"], 3) for k in ("V", "V1", "rigid", "static") if k in row}, flush=True)
    summ = {nm: dict(n=len(rows), hp_r_median=float(np.median([r[nm]["hp_r"] for r in rows])), rmse_median=float(np.median([r[nm]["rmse"] for r in rows]))) for nm in ("V", "V1", "rigid", "static") if nm in rows[0]}
    wins = {nm: int(sum(r["V"]["hp_r"] > r[nm]["hp_r"] for r in rows)) for nm in ("V1", "rigid", "static") if nm in rows[0]}
    json.dump(dict(note=__doc__, volume=E.VN, n_good_C3_frames=len(good), frames=rows, summary=summ, V_wins=wins, Y0=Y3), open(OUT + f"tomo/eval_C3_{E.VN}.json", "w"), indent=1)
    np.savez_compressed(OUT + f"tomo/eval_C3_{E.VN}_pred.npz", **keep); print(json.dumps(summ, indent=1), wins)
if __name__ == "__main__":
    main()
