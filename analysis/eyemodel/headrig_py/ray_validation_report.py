"""Table + figure for RayValidation.cs (the rig's own C# ray code, run headless): entrance pupil (paraxial analytic from
the same surfaces, finite-camera fit), off-axis pupil diameter ratio vs Mathur et al. 2013 (as fitted and quoted in
Aguirre 2019 Sci Rep 9:9360, local PDF: PDR = D cos((phi - beta)/E), empirical D 0.99, beta -5.30, E 1.12), glints
(code sphere vs independent analytic mirror solution; scan mesh vs real BN glints), Fresnel (code = Schlick vs exact).
usage: ray_validation_report.py <ray_validation.json> <out_prefix>"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import minimize, brentq
J = json.load(open(sys.argv[1])); pre = sys.argv[2]; nC, nA = J["nC"], J["nA"]; zP, rp = J["pupilDepth"], J["rp"]
S = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scan_eye/meta/080187a6d4be_014/numbers.json"))
R1, R2, t = S["cornea_front"]["R"], S["cornea_back"]["R"], S["cct"]
rows = []; ok = lambda d, tol: "PASS" if abs(d) <= tol else "FAIL"
# --- paraxial: image of the pupil (in aqueous, zP behind the apex) through back then front surface (reverse direction)
# surfaces as seen from the pupil looking out: back surface at depth t (radius R2, centre posterior... use standard
# sign convention with light travelling toward -z (outward): distances measured outward-positive.
def refr(n1, n2, R, u):   # n2/v - n1/u = (n2 - n1)/R ; light travels outward (toward the camera); R > 0 if centre is on the incoming side
    return n2 / ((n2 - n1) / R + n1 / u)
# outward axis s: positive toward the camera. Pupil at s = -zP; back surface vertex at s = -t, its centre of curvature at s = -t - R2 (posterior, i.e. on the incoming side) -> R = -R2 in this outward convention
u1 = -(zP - t)                          # object distance from the back surface vertex (object behind it: negative)
v1 = refr(nA, nC, -R2, u1)              # image distance from the back vertex (outward positive)
u2 = v1 - t                             # relative to the front vertex
v2 = refr(nC, 1.0, -R1, u2)             # entrance pupil position relative to the apex (negative = behind the apex)
m = (nA / nC) * (v1 / u1) * (nC / 1.0) * (v2 / u2)   # lateral magnification product (n1 v / n2 u per surface)
zE_par, M_par = -v2, m
# --- finite cameras: tan(alpha) = hE / (L + zE)  (zE = depth behind the apex)
F = np.array([p for p in J["entrance_finite"] if p[1] > 0]); L, ta = F[:, 0], F[:, 1]
A = np.c_[np.ones(len(L)), -ta]; hE, zE = np.linalg.lstsq(A, ta * L, rcond=None)[0]   # ta L = hE - ta zE
M_inf = J["entrance_inf_h"] / rp
rows += [("entrance pupil magnification (distant camera, parallel rays)", M_inf, M_par, 1.132, 0.01, "lit: Mathur 2013 via Aguirre 2019: 6.0/5.3 mm"),
         ("entrance pupil magnification (finite-camera fit)", hE / rp, M_par, 1.132, 0.01, ""),
         ("entrance pupil depth behind the apex (mm)", zE, zE_par, None, 0.05, f"real pupil at {zP:.3f}; schematic eyes ~0.5-0.6 mm anterior of the real pupil"),
         ("entrance pupil shift anterior of the real pupil (mm)", zP - zE, zP - zE_par, 0.56, 0.05, "Le Grand: 3.60 -> 3.04")]
# --- off-axis PDR
O = np.array(J["offaxis"]); ph = O[:, 0]; pdr = O[:, 1] / O[:, 2]
mathur = lambda p: 0.99 * np.cos(np.radians((p + 5.30) / 1.12)); pure = lambda p: np.cos(np.radians(p / 1.12))
Efit = brentq(lambda E: np.sum((np.cos(np.radians(ph[1:] / E)) - pdr[1:] / pdr[0]) * ph[1:]), 1.0, 1.5)
for p_, r_ in zip(ph, pdr): rows.append((f"pupil diameter ratio at {p_:.0f} deg", r_, float(np.cos(np.radians(p_))), float(pure(p_)), 0.01, "analytic = cos(phi) (no cornea); lit = cos(phi/1.12) (Mathur E, beta 0, D 1)"))
rows.append(("PDR width parameter E (fit to the code, beta 0)", Efit, 1.0, 1.12, 0.03, "Mathur 2013 empirical 1.12; Aguirre model 1.14"))
# --- glints: independent analytic mirror solution on the same sphere (R0, centre at the apex + R0)
G = J["glints"]; R0 = J["R0"]; cam = np.array([0, 0, -86.0])
LED = {"nasal": np.array([-19.00262, 0.4269424, -31.1234]), "temporal": np.array([26.29478, -5.806759, -20.57677])}
def mirror_point(Lp, R):
    c = np.array([0, 0, -13.85 + R])
    def err(a):   # point on the sphere by angles (theta from -z axis, phi)
        th, phi = a; n = np.array([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), -np.cos(th)]); P = c + R * n
        i = (P - cam) / np.linalg.norm(P - cam); r = i - 2 * (i @ n) * n; w = (Lp - P) / np.linalg.norm(Lp - P); return 1 - r @ w
    best = min((minimize(err, [th0, ph0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000)) for th0 in (0.1, 0.3, 0.5) for ph0 in np.linspace(-3, 3, 7)), key=lambda r: r.fun)
    th, phi = best.x; return c + R * np.array([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), -np.cos(th)])
g = {(x["led"], x["surface"]): np.array([x["x"], x["y"], x["z"]]) for x in G}
for k in ("nasal", "temporal"):
    P = mirror_point(LED[k], R0); d = np.linalg.norm(g[(k, "sphere_R0")] - P)
    rows.append((f"glint ({k}) on the R0 sphere: code vs analytic mirror (mm)", float(d), 0.0, None, 0.02, f"code ({g[(k,'sphere_R0')][0]:.3f},{g[(k,'sphere_R0')][1]:.3f}) analytic ({P[0]:.3f},{P[1]:.3f})"))
# Purkinje I (virtual image) depth for a distant source: R/2 behind the apex (convex mirror)
rows.append(("Purkinje I image depth behind the apex, distant source (mm)", R0 / 2, R0 / 2, 3.9, 0.3, "convex mirror f = R/2; lit ~3.9 mm (R 7.8)"))
# separation vs the real BN glints (picture px -> mm with the limbus 393.7 px = 5.85 mm)
pxmm = 393.7 / 5.85; real = np.hypot(772.538 - 293.366, 520.007 - 549.017) / pxmm
for surf in ("scan_mesh", "sphere_R0"):
    sep = float(np.linalg.norm((g[("nasal", surf)] - g[("temporal", surf)])[:2]))
    rows.append((f"glint separation nasal-temporal, {surf} (mm)", sep, None, float(real), 0.05 * real, "real BN f531 glints 480 px; LED positions were FITTED to these glints (old Le Grand eye): not independent"))
# --- Fresnel: code (Schlick) vs exact unpolarized
def exactT(th, n):
    ci = np.cos(np.radians(th)); st = np.sin(np.radians(th)) / n; ct = np.sqrt(1 - st ** 2)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2; rpp = ((ct - n * ci) / (ct + n * ci)) ** 2; return 1 - 0.5 * (rs + rpp)
FR = np.array(J["fresnel_T"])
for th in (0, 30, 45, 60, 70, 80):
    T = float(FR[FR[:, 0] == th, 1][0]); rows.append((f"Fresnel T air->cornea at {th} deg", T, float(exactT(th, nC)), None, 0.01 * float(exactT(th, nC)), "code = Schlick approximation; analytic = exact unpolarized"))
# --- table
out = ["| quantity | model (C# ray code) | analytic (same surfaces) | literature | tolerance | result | note |", "|---|---|---|---|---|---|---|"]
for nm, mv, an, lit, tol, note in rows:
    ref = an if an is not None else lit; res = ok(mv - ref, tol) if ref is not None else "-"
    if an is not None and lit is not None and "Fresnel" not in nm and "glint" not in nm: res += f" / lit {ok(mv - lit, max(tol, 0.03 * abs(lit)))}"
    fmt = lambda v: "-" if v is None else f"{v:.4f}"
    out.append(f"| {nm} | {fmt(mv)} | {fmt(an)} | {fmt(lit)} | {tol:.3g} | {res} | {note} |")
open(pre + ".md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
# --- figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
pp = np.linspace(0, 45, 100); ax[0].plot(ph, pdr, "ko", label="rig ray code (scan cornea, circular pupil, no angle alpha)"); ax[0].plot(pp, np.cos(np.radians(pp)), "g:", label="cos(phi): no cornea")
ax[0].plot(pp, pure(pp), "b--", label="cos(phi/1.12): Mathur width, beta 0"); ax[0].plot(pp, mathur(pp), "r-", label="Mathur 2013 empirical (D .99, beta -5.3, E 1.12)")
ax[0].set_xlabel("viewing angle (deg)"); ax[0].set_ylabel("pupil diameter ratio"); ax[0].legend(fontsize=7); ax[0].set_title("off-axis entrance pupil")
ax[1].plot(1 / L, ta, "ko"); xx = np.linspace(0, 1 / L.min(), 50); ax[1].plot(xx, hE / (1 / xx + zE) if True else 0, "r-")
ax[1].set_xlabel("1 / camera distance (1/mm)"); ax[1].set_ylabel("tan(edge angle)"); ax[1].set_title(f"entrance pupil: M {hE / rp:.3f} (paraxial {M_par:.3f}), depth {zE:.2f} mm (paraxial {zE_par:.2f})", fontsize=9)
th = np.arange(0, 86); ax[2].plot(FR[:, 0], FR[:, 1], "ko", label="rig code (Schlick)"); ax[2].plot(th, exactT(th, nC), "r-", label="exact Fresnel (unpolarized)"); ax[2].set_xlabel("incidence (deg)"); ax[2].set_ylabel("T air->cornea"); ax[2].legend(fontsize=8); ax[2].set_title("Fresnel transmission")
fig.tight_layout(); fig.savefig(pre + ".png", dpi=110)
