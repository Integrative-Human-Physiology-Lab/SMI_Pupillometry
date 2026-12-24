"""Lid pose of the CLOSED C1 views from the closed lid MARGIN (the closure agent's cl_margin curve per frame, pose/C1_closedM.npz:
the skin -> roots edge = the anterior margin = the lash line). The f531 root line (lash line) is rotated about the globe centre
(lid angle a_r about x, yaw about y, roll about z) and slid by the C1 OPEN view's slide (the eye's place in the goggle does not change
during the closure), plus the angle-profile slope c1; fitted so that it projects onto the margin curve (vertical residual at the
projected column, soft-L1 1.5 px). Start: a -50, yaw -13.5, roll -3.3 (the closure agent's closed -> open T_CO).
usage: mc_closedpose.py OPENVIEW view1,view2,...  (CPU)"""
import sys, json, numpy as np, torch
from scipy.optimize import least_squares
import mc_geom as MG, mc_render as MR, mc_views as MV
A = MG.anchors(); RL = MG.RootLine(A); CM = np.load(MG.LM + "closure/pose/C1_closedM.npz"); fr, MY, MX = CM["frames"], CM["margin_y"], CM["margin_x"]
openv = MV.load_view(sys.argv[1]); slide = np.asarray(openv["rig"], float)[1:4]
sv = torch.linspace(0, RL.length, 300, device=MG.dev); P0 = RL.torch_xyz(sv)[0][:, None]           # (300, 1, 3)
res = json.load(open(MG.OUT + "poses.json"))
for nm in sys.argv[2].split(","):
    v = MV.load_view(nm); g = int(v["g"]); i = np.where(fr == g)[0]
    if not len(i): print(nm, "no margin: skipped"); continue
    my = MY[i[0]]; ok = np.isfinite(my); VS = MR.ViewSet([dict(v, mask=np.ones((MR.H2, MR.W2)))])
    def resid(x):
        a, yaw, roll, c1 = x
        VS.rig[0] = MG.T64([a, *slide, yaw, roll]); VS.prof[0, :, 0] = 0; VS.prof[0, :, 1] = float(c1); VS.prof[0, :, 2] = 0
        with torch.no_grad(): q, _, _ = VS.transform(P0)
        q = q[:, 0, 0, 0].cpu().numpy() * 2 + 0.5                                                   # full picture px
        yi = np.interp(q[:, 0], MX[ok], my[ok], left=np.nan, right=np.nan); r = q[:, 1] - yi
        return np.where(np.isfinite(r), r, 0.0) / 1.5
    best = None
    for a0 in (-60, -55, -50, -45, -40):
        r = least_squares(resid, [a0, -13.5, -3.3, 0.0], loss="soft_l1", x_scale=[1, 1, 1, 1], diff_step=1e-3)
        if best is None or r.cost < best.cost: best = r
    x = best.x; rr = resid(x) * 1.5; n_on = int((rr != 0).sum())
    rig = np.r_[x[0], slide, x[1], x[2]]; v["rig"] = rig; v["prof"] = np.array([[0.0, x[3], 0.0]]); v["pose_src"] = "mc_closedpose: root line on the closure agent's margin"
    v["mask"] = MV.roi_mask(v, RL); MV.save(v)
    res[nm] = dict(x=rig.tolist() + [x[3], 0.0], method="margin", margin_resid_med_px=float(np.median(np.abs(rr[rr != 0]))), margin_resid_p90_px=float(np.percentile(np.abs(rr[rr != 0]), 90)), n_on=n_on)
    print(nm, "a %.1f yaw %.1f roll %.1f c1 %.1f | margin residual median %.1f px p90 %.1f (n %d)" % (x[0], x[1], x[2], x[3], res[nm]["margin_resid_med_px"], res[nm]["margin_resid_p90_px"], n_on), flush=True)
    json.dump(res, open(MG.OUT + "poses.json", "w"), indent=1)
