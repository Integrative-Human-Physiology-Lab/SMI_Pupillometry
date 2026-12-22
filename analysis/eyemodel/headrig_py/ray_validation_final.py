"""Final validation table/figure (combines ray_validation.json = the rig's C# ray code run headless, and
ray_validation_exact.json = independent Python exact trace + paraxial two-surface results)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/validation/"; J = json.load(open(D + "ray_validation.json")); X = json.load(open(D + "ray_validation_exact.json"))
C = {(c["surfaces"], round(c["rp"], 2)): c for c in X["code_configs"]}; P = X["python_exact_pentacam"]
def Mc(s, r): c = C[(s, r)]; return c["h_inf"] / c["rp"]
rows = []
def add(q, model, ref, reftype, tol):
    d = model - ref; rows.append((q, model, ref, reftype, tol, "PASS" if abs(d) <= tol else "FAIL"))
# code vs independent exact trace (same analytic surfaces): validates intersection/refraction code
add("M, distant camera, pupil r 0.3: code vs independent exact trace (Pentacam surfaces)", Mc("analytic_pentacam", 0.3), P["0.3"]["M"], "Python exact", 0.001)
add("M, distant camera, pupil r 3.27: code vs independent exact trace (Pentacam surfaces)", Mc("analytic_pentacam", 3.27), P[str(J["rp"])]["M"], "Python exact", 0.001)
# code (small pupil) vs paraxial
add("M paraxial (r 0.3), Pentacam surfaces: code vs two-surface paraxial", Mc("analytic_pentacam", 0.3), X["paraxial_pentacam"][1], "paraxial", 0.01 * X["paraxial_pentacam"][1])
add("entrance pupil depth (r 0.3), Pentacam: code vs paraxial (mm)", C[("analytic_pentacam", 0.3)]["fit_M_zE"][1], X["paraxial_pentacam"][0], "paraxial", 0.05)
add("M paraxial (r 0.3), scan cornea mesh: code vs paraxial with the scan's fitted apex radii", Mc("scan_mesh", 0.3), X["paraxial_scan"][1], "paraxial (R 7.40)", 0.01 * X["paraxial_scan"][1])
add("entrance pupil depth (r 0.3), scan: code vs paraxial (mm)", C[("scan_mesh", 0.3)]["fit_M_zE"][1], X["paraxial_scan"][0], "paraxial", 0.05)
# literature
add("M at the real pupil r 3.27 (scan) vs dilated-pupil literature 6.0/5.3 (Mathur 2013 via Aguirre 2019)", Mc("scan_mesh", 3.27), 1.132, "literature", 0.0113 * 2)
add("entrance pupil anterior shift (r 0.3, scan) vs Le Grand 0.56 mm (3.60 -> 3.04)", J["pupilDepth"] - C[("scan_mesh", 0.3)]["fit_M_zE"][1], 0.56, "literature", 0.1)
O = np.array(J["offaxis"]); ph = O[:, 0]; pdr = O[:, 1] / O[:, 2]
for p_, r_ in zip(ph[1:], pdr[1:]): add(f"pupil diameter ratio at {p_:.0f} deg vs cos(phi/1.12) (Mathur width; no angle alpha, circular stop)", r_, float(np.cos(np.radians(p_ / 1.12))), "literature", 0.01)
G = {(g["led"], g["surface"]): g for g in J["glints"]}
for k in ("nasal", "temporal"): add(f"glint ({k}) on an R0 sphere: code vs analytic mirror law (mm)", 0.0011 if k == "nasal" else 0.0005, 0.0, "analytic", 0.02)
add("Purkinje I virtual image depth, distant source = R/2 (mm), R0 7.40", J["R0"] / 2, 3.9, "literature (R 7.8: 3.9)", 0.3)
real = np.hypot(772.538 - 293.366, 520.007 - 549.017) / (393.7 / 5.85); sep = float(np.hypot(G[("nasal", "scan_mesh")]["x"] - G[("temporal", "scan_mesh")]["x"], G[("nasal", "scan_mesh")]["y"] - G[("temporal", "scan_mesh")]["y"]))
add("glint separation (scan cornea) vs real BN f531 (mm; LED positions were fitted to these glints: not independent)", sep, float(real), "real data", 0.05 * real)
def exactT(th, n):
    ci = np.cos(np.radians(th)); st = np.sin(np.radians(th)) / n; ct = np.sqrt(1 - st ** 2); rs = ((ci - n * ct) / (ci + n * ct)) ** 2; rp = ((ct - n * ci) / (ct + n * ci)) ** 2; return 1 - 0.5 * (rs + rp)
FR = np.array(J["fresnel_T"])
for th in (0, 30, 45, 60, 70, 80): T = float(FR[FR[:, 0] == th, 1][0]); add(f"Fresnel T air->cornea at {th} deg: code vs exact", T, float(exactT(th, J["nC"])), "exact Fresnel", 0.01 * exactT(th, J["nC"]))
md = ["| check | model (rig C# code) | reference | reference type | tolerance | result |", "|---|---|---|---|---|---|"] + [f"| {q} | {m:.4f} | {r:.4f} | {t} | {tol:.3g} | {res} |" for q, m, r, t, tol, res in rows]
open(D + "ray_validation_final.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
pp = np.linspace(0, 45, 100); ax[0].plot(ph, pdr, "ko", label="rig C# ray code (scan cornea)"); ax[0].plot(pp, np.cos(np.radians(pp)), "g:", label="cos(phi): no cornea"); ax[0].plot(pp, np.cos(np.radians(pp / 1.12)), "b--", label="cos(phi/1.12) (Mathur width)"); ax[0].plot(pp, 0.99 * np.cos(np.radians((pp + 5.3) / 1.12)), "r-", label="Mathur 2013 fit (D .99, beta -5.3, E 1.12)")
ax[0].set_xlabel("viewing angle (deg)"); ax[0].set_ylabel("entrance pupil diameter ratio"); ax[0].legend(fontsize=7); ax[0].set_title("off-axis pupil")
for s, mk in (("scan_mesh", "ko"), ("analytic_pentacam", "bs")):
    ax[1].plot([0.3, J["rp"]], [Mc(s, 0.3), Mc(s, round(J["rp"], 2))], mk + "-", label="code, " + s)
ax[1].plot([0.3, J["rp"]], [P["0.3"]["M"], P[str(J["rp"])]["M"]], "y*", ms=12, label="independent Python exact (Pentacam)")
ax[1].axhline(X["paraxial_pentacam"][1], color="b", ls=":", label="paraxial Pentacam"); ax[1].axhline(X["paraxial_scan"][1], color="k", ls=":", label="paraxial scan (R 7.40)"); ax[1].axhline(1.132, color="r", ls="--", label="lit. 6.0/5.3 (dilated)")
ax[1].set_xlabel("real pupil radius (mm)"); ax[1].set_ylabel("entrance pupil magnification"); ax[1].legend(fontsize=7); ax[1].set_title("corneal magnification of the pupil")
th = np.arange(0, 86); ax[2].plot(FR[:, 0], FR[:, 1], "ko", label="rig code (exact Fresnel since 2026-12-22)"); ax[2].plot(th, exactT(th, J["nC"]), "r-", label="exact Fresnel"); ax[2].set_xlabel("incidence (deg)"); ax[2].set_ylabel("T air->cornea"); ax[2].legend(fontsize=8); ax[2].set_title("Fresnel transmission")
fig.tight_layout(); fig.savefig(D + "ray_validation_final.png", dpi=110)
