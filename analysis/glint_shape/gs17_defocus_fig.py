"""GLINT_SHAPE defocus figure: the medium glint M (unsaturated) linear second moments vs eye depth dz (gs05 pose), still frames after
lens removal, with the thin-lens predictions (pillbox var c^2/16 + core) for the blur_model calibration (D 4.49 mm, s 70 mm) and for
focus at the glint images (s 73.2 mm). M's virtual image depths from gs07 (73.05 / 73.28 mm at dz 0; + dz)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gs_optics as o
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/"; rid = "BN_070622_L"; C = D + "crops/" + rid + "_"
P = np.load(C + "profile.npz"); mn = list(P["mnames"]); M = P["M"]; z = np.load(C + "meta.npz"); meta = z["meta"]; cols = list(z["cols"]); t = meta[:, 0] / 30; n = len(t)
p = np.load(C + "pose.npz"); dz = np.full(n, np.nan); dz[p["idx"]] = p["dz"]
tx, ty = meta[:, cols.index("t_x")], meta[:, cols.index("t_y")]; v = np.full(n, np.nan); v[1:-1] = np.hypot(tx[2:] - tx[:-2], ty[2:] - ty[:-2]) / 2
cxx, cyy = M[:, mn.index("m_cxx")], M[:, mn.index("m_cyy")]
ok = (t > 480) & (v < 0.5) & np.isfinite(dz) & (meta[:, cols.index("m_tophat")] > 120) & (meta[:, cols.index("blink")] == 0) & (cxx < 6) & (cyy < 9)
src = json.load(open(D + "M_SOURCE_%s.json" % rid)); zh, zv = src["depth_h_v_mm"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5)); dd = np.linspace(-0.5, 0.5, 50)
for a, y, z0, nm in ((ax[0], cxx, zh, "horizontal"), (ax[1], cyy, zv, "vertical")):
    q = np.percentile(dz[ok], np.linspace(0, 100, 11)); xc, yc, ye = [], [], []
    for lo, hi in zip(q[:-1], q[1:]):
        s = ok & (dz >= lo) & (dz < hi); xc.append(np.median(dz[s])); yc.append(np.median(y[s])); ye.append(1.25 * np.std(y[s]) / np.sqrt(s.sum()))
    a.errorbar(xc, yc, ye, fmt="ko", label="measured (deciles of dz, n %d frames)" % ok.sum())
    base = np.median(y[ok])
    for Dap, s_, col in ((4.486, 70.0, "C3"), (4.486, 73.2, "C2"), (3.2, 73.2, "C0")):
        c = o.blur_diam(z0 + dd, D=Dap, s=s_); c0 = o.blur_diam(np.array([z0]), D=Dap, s=s_)[0]
        a.plot(dd, base + (c ** 2 - c0 ** 2) / 16, color=col, label="thin lens D %.1f s %.1f: c(dz=0) %.1f px" % (Dap, s_, c0))
    a.set_ylim(base - 2, base + 4); a.set_xlabel("eye depth dz (mm, + = away from camera)"); a.set_ylabel("M linear variance, %s (px^2)" % nm); a.legend(fontsize=7)
    a.set_title("%s: total M variance %.2f px^2 (a 70-mm focus alone would give %.1f)" % (nm, base, (o.blur_diam(np.array([z0]), 4.486, 70.0)[0] ** 2) / 16), fontsize=9)
plt.tight_layout(); plt.savefig(D + "FIG_DEFOCUS_%s.png" % rid, dpi=100)
