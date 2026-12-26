"""Export of the low + high lid lashes (cs_joint boot samples) + overlays. usage: cs_joint_export.py"""
from cs_joint import *
B = pickle.load(open(O + "joint_boot_tip1.pkl", "rb")); assert B["names"] == LS; R = B["runs"]; H = np.array([r["h"] for r in R]); X = np.array([r["X"] for r in R]); tip = H[:, :, 3]; a, b = LI_["A"], LI_["B"]; q = np.percentile(tip, [5, 50, 95], axis=0)
nlow = np.array([sum(o[0] == l and not HI(o[1]) for o in OBS) for l in LS]); nhigh = np.array([sum(o[0] == l and HI(o[1]) for o in OBS) for l in LS]); st = [r["start"] for r in R]
print(len(R), "samples; A tip", q[:, a].round(1), "B", q[:, b].round(1), "B - A sd %.2f" % (tip[:, b] - tip[:, a]).std(), "corr A tip vs start %.2f" % np.corrcoef(tip[:, a], st)[0, 1]); [print("  by terms", t, np.mean([tip[i, a] for i, r in enumerate(R) if r["terms"] == t]).round(2)) for t in TOG]
for i, l in enumerate(LS): print(l, "tip %.1f (%.1f-%.1f)" % (q[1, i], q[0, i], q[2, i]), "views low/high", nlow[i], nhigh[i], "relative to A sd %.2f" % (tip[:, i] - tip[:, a]).std())
np.savez(O + "CLUMP3D_BN_LEFT_v2.npz", names=np.array(LS), X_samples=X, height_mm_ctrl=H, uv_ctrl=np.array([r["uv"] for r in R]), terms=np.array([r["terms"] for r in R]), tip_p5_50_95=q, views_low=nlow, views_high=nhigh, supported_low_and_high=np.array([l in "AB" for l in LS]), clump_lines="preliminary 2/3",
    note="rig mm, lid pose of frame 42957 (NOT 50009). A = arc (Valentin: own lash), L12 = lash 8. Only A and B are seen at low and high lid (B high only in clip 3, 42620-24 in clip 2); R high only; L* low lid only. Visible parts only, roots not included. Carry all samples. Not validated against any shadow. Replaces CLUMP3D_BN_LEFT.npz (superseded: wrong skin edge / no-slip).")
r = torch.load(O + "soft_all_3.0.pt"); P = project(r["X"], r["ps"]); I = []
for f in (42618, 42622, 42957, 42960, 42966):
    im = np.clip(cv2.resize(raw(f)[290:640, 1040:1451], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) * 1.4, 0, 255).astype(np.uint8); im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR); o_ = im.copy(); Y = r["X"] @ RmB(r["ps"])[FI[f]].T + r["ps"][FI[f], 3:]; u_, v_, _ = proj(Y.reshape(-1, 3)); p = torch.stack([u_, v_], 1).reshape(len(LS), NC_, 2).numpy()
    for i, l in enumerate(LS): c = (0, 0, 255) if l == "A" else (0, 200, 255) if l == "B" else (255, 200, 0) if l == "R" else (200, 120, 0); cv2.polylines(o_, [((p[i] - [1040, 290] + .5) * 2).astype(np.int32)], False, c, 1 if l not in "ABR" else 2, cv2.LINE_AA)
    if f in VL: cv2.polylines(o_, [((VL[f] - [1040, 290] + .5) * 2).astype(np.int32)], False, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(im, str(f), (10, 690), 0, 1, (255, 255, 255), 2); I.append(np.vstack([im, o_]))
cv2.imwrite(O + "fig_joint.png", np.hstack(I))
# is lash B (fitted mostly at high lid) visible where the model puts it at LOW lid? dark-line score along the predicted curve, best of +-8 px sideways, vs the same for curves moved 14-26 px away
RN = [r] + [torch.load(O + f"soft_{t}_3.0.pt") for t in ("lashes", "+line", "+skin")]
for f in (42616, 42618, 42954, 42957, 42622, 42960, 42966):
    for l in "AB":
        o = []; c = []
        for q_ in RN:
            Y = q_["X"][LI_[l]] @ RmB(q_["ps"])[FI[f]].T + q_["ps"][FI[f], 3:]; u_, v_, _ = proj(Y); p = torch.stack([u_, v_], 1); t = F.normalize(p[-1] - p[0], dim=0); n = torch.stack([-t[1], t[0]]); g = lambda k: float(line((p + k * n)[None], f, 1.6)[0]); o.append(max(g(k) for k in np.arange(-8, 8.1, 1))); c.append(np.mean([max(g(k + e) for k in np.arange(-8, 8.1, 1)) for e in (-26, 26)]))
        print("visible?", f, l, "score per fit", np.round(o, 2), "elsewhere", np.round(c, 2))
