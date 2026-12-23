"""Source angular radius alpha from the DARK BAND hanging from the lid border (2026-12-22, coordinator's primary target; all-eyes data
LASH_MATCH/feynman/all_eyes/all_eyes_iris_darkening.json: band profile along the pupil column, d px below the border, encoded grey /
lower-iris grey). Physics: the anterior lid-margin edge A (border back-projected on the globe + h = 1.36 mm along the outward normal,
the job's LidMarginStrip) occludes a uniform disc source (angular radius alpha, centre elevation el_c, az ~0). A receiver X at d px
below the border sees A at outside elevation el_edge(d) (sclera / cornea surface: straight line X -> A; iris seen through the cornea:
the refracted ray from the iris point that passes A); the source part ABOVE el_edge is hidden: visible fraction F = segment of the disc
below el_edge. Linear brightness = c0 + c1 F(d). Fit el_c, alpha, c0, c1 to BN's measured profile (gap groups 40-90, >90) converted to
LINEAR light (gamma 0.30 / 0.45, pupil black 13, bot30 grey 89.9), for a bracket of the gap inside each group (geometry depends on
where the border sits); and the across-eye summary (min at 8 px, half-recovery at 30 px) -> alpha ~ el_edge(30) - el_edge(8),
el_c ~ el_edge(30). The margin height h is the main geometric unknown: also h = 0.7 mm.
usage: band_alpha.py   (repo .venv) -> ../band_alpha.json, ../band_alpha.png"""
import sys, json, numpy as np
from scipy.optimize import least_squares, brentq
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
D0 = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"; AE = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/all_eyes/all_eyes_iris_darkening.json"))
NC = 1.3375; CC = np.array([0, 0, G.COR_Z]); APEX_Z = G.COR_Z - G.COR_R; IRIS_Z = APEX_Z + 3.6; LIMB = 5.9
CX, CY, RP = 580.0, 505.0, 245.0   # BN pupil (picture px) for the column geometry
def refract(d, n, n1, n2):
    d = d / np.linalg.norm(d); c = -n @ d; r = n1 / n2; k = 1 - r * r * (1 - c * c); return None if k < 0 else r * d + (r * c - np.sqrt(k)) * n
def el_of(v): return float(np.degrees(np.arctan2(v[1], -v[2])))
def receiver(px, py):
    """first visible surface along the camera ray: ('surf', X) on sclera/cornea outside the limbus, or ('iris', Q) through the cornea"""
    X, n = G.globe_hit(px, py); X = X if X.ndim == 1 else X[0]
    if np.hypot(X[0], X[1]) > LIMB or np.linalg.norm(X - CC) > G.COR_R + 1e-3: return "surf", X
    d = X - G.C; d /= np.linalg.norm(d); nn = (X - CC) / G.COR_R; din = refract(d, nn, 1.0, NC); t = (IRIS_Z - X[2]) / din[2]; return "iris", X + t * din
def el_edge(d_px, gap, h):
    by = CY - RP - gap; B, nB = G.globe_hit(CX, by); B = B if B.ndim == 1 else B[0]; nB = nB if nB.ndim == 1 else nB[0]; A = B + h * nB
    kind, X = receiver(CX, by + d_px)
    if kind == "surf": return el_of(A - X), kind
    def miss(e):   # inside ray from the iris point at inside elevation e -> exit on the cornea -> outside ray; its height at A's depth minus A's height
        dd = np.array([0, np.sin(e), -np.cos(e)]); oc = X - CC; b = oc @ dd; c = oc @ oc - G.COR_R ** 2; t = -b + np.sqrt(b * b - c); P = X + t * dd
        o = refract(dd, -(P - CC) / G.COR_R, NC, 1.0)
        if o is None: return np.nan, None
        s = (A[2] - P[2]) / o[2]; return P[1] + s * o[1] - A[1], o
    es = np.radians(np.linspace(-10, 85, 400)); m = np.array([miss(e)[0] for e in es]); ok = np.isfinite(m); k = np.where(ok[:-1] & ok[1:] & (np.sign(m[:-1]) != np.sign(m[1:])))[0]
    if not len(k): return np.nan, kind
    e0 = brentq(lambda e: miss(e)[0], es[k[0]], es[k[0] + 1]); return el_of(miss(e0)[1]), kind
def seg(u): u = np.clip(u, -1, 1); return (np.arccos(-u) + u * np.sqrt(1 - u * u)) / np.pi
BNp = AE["eyes"]["BN_070622_LEFT"]["band_profile_enc_norm_bot30"]; OUT = dict(note=__doc__.split("usage")[0], fits={}, across_eyes={})
for grp, gaps in (("40-90", (50, 65, 80)), (">90", (110, 150, 200))):
    dd = np.array(BNp[grp]["d"], float); pr = np.array([np.nan if v is None else v for v in BNp[grp]["prof"]], float)
    for gam in (0.30, 0.45):
        lin = np.clip(pr * 89.9 - 13.0, 0.1, None) ** (1 / gam); lin /= np.nanmax(lin[(dd >= 60) & (dd <= 100)])
        m = (dd >= 8) & (dd <= 110) & np.isfinite(lin)
        for gap in gaps:
            for h in (1.36, 0.7):
                E = np.array([el_edge(v, gap, h)[0] for v in dd[m]]); kinds = sorted({el_edge(v, gap, h)[1] for v in dd[m][::10]}); ok = np.isfinite(E)
                f = least_squares(lambda p: (p[0] + p[1] * seg((E[ok] - p[2]) / p[3]) - lin[m][ok]), [0.3, 0.7, float(np.nanmedian(E[ok][(dd[m][ok] > 25) & (dd[m][ok] < 35)])), 8], bounds=([-1, 0, -40, 0.3], [2, 3, 80, 60]))
                OUT["fits"][f"{grp}|g{gam}|gap{gap}|h{h}"] = dict(el_c=float(f.x[2]), alpha=float(f.x[3]), c0=float(f.x[0]), c1=float(f.x[1]), rms=float(np.sqrt(np.mean(f.fun ** 2))),
                                                                 el_edge_8=float(E[np.argmin(abs(dd[m] - 8))]), el_edge_30=float(E[np.argmin(abs(dd[m] - 30))]), receiver=kinds)
                print(grp, gam, gap, h, {k: round(v, 2) if isinstance(v, float) else v for k, v in OUT["fits"][f"{grp}|g{gam}|gap{gap}|h{h}"].items()}, flush=True)
# across eyes: min at 8 px, half-recovery at 30 px (IQR 23-42) -> el_c = el_edge(30), alpha ~ el_edge(30) - el_edge(8) (the min = the source just fully hidden)
for gap in (65, 110, 150, 200):
    for h in (1.36, 0.7):
        e8, e23, e30, e42 = (el_edge(v, gap, h)[0] for v in (8, 23, 30, 42))
        OUT["across_eyes"][f"gap{gap}|h{h}"] = dict(el_c=e30, alpha=e30 - e8, alpha_iqr=[e23 - e8, e42 - e8], receiver_30=el_edge(30, gap, h)[1])
        print("across", gap, h, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in OUT["across_eyes"][f"gap{gap}|h{h}"].items()}, flush=True)
json.dump(OUT, open(f"{D0}/band_alpha.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for k_, grp in enumerate(("40-90", ">90")):
    dd = np.array(BNp[grp]["d"], float); pr = np.array([np.nan if v is None else v for v in BNp[grp]["prof"]], float); gap = 65 if grp == "40-90" else 150
    lin = np.clip(pr * 89.9 - 13.0, 0.1, None) ** (1 / 0.45); lin /= np.nanmax(lin[(dd >= 60) & (dd <= 100)]); m = (dd >= -10) & (dd <= 120)
    ax[k_].plot(dd[m], lin[m], "k.", label="BN real, linear (gamma 0.45)"); F_ = OUT["fits"][f"{grp}|g0.45|gap{gap}|h1.36"]
    E = np.array([el_edge(v, gap, 1.36)[0] for v in dd[m]]); ax[k_].plot(dd[m], F_["c0"] + F_["c1"] * seg((E - F_["el_c"]) / F_["alpha"]), "r-", label=f"lid-edge penumbra: el_c {F_['el_c']:.1f}, alpha {F_['alpha']:.1f} deg")
    ax[k_].set_title(f"BN band, gap {grp} (geometry at gap {gap} px, margin h 1.36 mm)"); ax[k_].set_xlabel("px below the border"); ax[k_].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{D0}/band_alpha.png", dpi=100)
