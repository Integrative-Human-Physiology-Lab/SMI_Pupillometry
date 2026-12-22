"""ANATOMY CHECK of the exact eye the renders use (anatomical default 2026-12-21): Pentacam population cornea (front R 7.89
Q -0.23, back R 6.18 Q -0.31, CCT 0.55; apex at depth 0) + Meta OCT IrisMorph population_mean.irm evaluated exactly as
IrisMorph.cs does (per-vertex quadratic in the pupil radius rp; s = (rho - rp)/(RROOT - rp); visible to the limbus 5.85).
(a) horizontal + vertical sections (mm), (b) references overlaid: raw Meta OCT scans near this rp (mean +- SD), ASOCT-MSDC
iris (large-pupil stratum and all) and the ASOCT ACD profile; residual table with literature SDs and flags.
usage: anatomy_check.py out_prefix rp_mm [upper_lid_mm_above_pupil]"""
import sys, glob, struct, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pre = sys.argv[1]; RP = float(sys.argv[2]); LID = float(sys.argv[3]) if len(sys.argv) > 3 else None
B0 = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"
Rf, Qf, Rb, Qb, CCT, LIMB = 7.89, -0.23, 6.18, -0.31, 0.55, 5.85
def conic(r, R, Q): return (R - np.sqrt(np.maximum(R * R - (1 + Q) * r * r, 0))) / (1 + Q)
front = lambda r: conic(r, Rf, Qf); backC = lambda r: CCT + conic(r, Rb, Qb)
def back(r):   # = ForwardIris.BackDepth: Pentacam conic inside r 3.5, blended (3.5-4.5) into front + normal pachymetry -> 0.70 at the limbus
    r = np.asarray(r, float); r0 = 3.0; sec = lambda q: np.sqrt(1 + (q / np.sqrt(np.maximum(1e-6, Rf * Rf - (1 + Qf) * q * q))) ** 2)
    t0 = (backC(r0) - front(r0)) / sec(r0); tN = t0 + (0.70 - t0) * np.clip((r - r0) / (5.85 - r0), 0, 1)
    p = front(r) + tN * sec(r); x = np.clip((r - (r0 - 0.5)) / 1.0, 0, 1); w = x * x * (3 - 2 * x); return (1 - w) * backC(r) + w * p
MODEL = os.environ.get("MODEL", B0 + "/iris_morph/models/population_mean.irm"); GRIDS = os.environ.get("GRIDS", B0 + "/iris_morph/grids")
b = open(MODEL, "rb").read(); assert b[:4] == b"IRM1"
NA, NS, DEG, K = struct.unpack("<4i", b[4:20]); RROOT, rpMin, rpMax = struct.unpack("<3f", b[20:32]); o = 32; G = NA * NS
cF = np.frombuffer(b, "<f4", (DEG + 1) * G, o).reshape(DEG + 1, NA, NS); o += 4 * (DEG + 1) * G
cB = np.frombuffer(b, "<f4", (DEG + 1) * G, o).reshape(DEG + 1, NA, NS); o += 4 * (DEG + 1) * G
cC = np.frombuffer(b, "<f4", (DEG + 1) * 2, o).reshape(DEG + 1, 2)
rpE = float(np.clip(RP, 0.5, RROOT - 0.5)); pw = rpE ** np.arange(DEG + 1)
F = np.tensordot(pw, cF, 1); Bk = np.tensordot(pw, cB, 1); sc = (np.arange(NS) + 0.5) / NS; rho = rpE + sc * (RROOT - rpE)
th = (np.arange(NA) + 0.5) / NA * 2 * np.pi
def prof(S, ang):   # profile along an angle (OCT device frame), nearest angular bin +- 2 bins averaged
    i = int(round(ang / (2 * np.pi) * NA - 0.5)) % NA; idx = [(i + k) % NA for k in range(-2, 3)]; return S[idx].mean(0)
# raw scans near this rp
raws = []
for f in sorted(glob.glob(GRIDS + "/*.npz")):
    z = np.load(f, allow_pickle=False)
    if abs(float(z["rp"]) - RP) < 0.2: raws.append((np.nanmean(z["F"], 0), np.nanmean(z["B"], 0), float(z["rp"])))
rawF = np.array([np.interp(rho, float(r) + sc * (RROOT - float(r)), f) for f, _, r in raws]); rawB = np.array([np.interp(rho, float(r) + sc * (RROOT - float(r)), bb) for _, bb, r in raws])
A = np.load(B0 + "/scan_eye/asoct_iris_profile.npz", allow_pickle=False); Ra = A["R"]; PM = A["PM"].mean(1)
lg = PM > np.percentile(PM, 66.6); ant_l = np.nanmean(A["A"][lg].mean(1), 0); post_l = np.nanmean(A["P"][lg].mean(1), 0)
ACD_r = np.arange(6); ACD_ref = np.array([3.13, 3.06, 2.87, 2.39, 1.68, 0.86])
# ----- figure
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, (nm, a0, a1, lab0, lab1) in zip(axs, [("HORIZONTAL (eye-frame x; device angles 0/180 deg, OCT right eye mirrored to left)", 0.0, np.pi, "+x", "-x"),
                                              ("VERTICAL (eye-frame y; device angles 90/270 deg)", np.pi / 2, 3 * np.pi / 2, "+y (up)", "-y (down)")]):
    r = np.linspace(0, 6.3, 400); ax.plot(r, front(r), "b", lw=2, label="cornea front (Pentacam pop. R 7.89 Q -0.23)"); ax.plot(-r, front(r), "b", lw=2)
    ax.plot(r, back(r), "b--", lw=1.5, label="cornea back (render: conic R 6.18 Q -0.31 to r 3, then normal pachymetry -> 0.70 at limbus)"); ax.plot(-r, back(r), "b--", lw=1.5)
    ax.plot(r, backC(r), color="lightblue", lw=1, ls=":", label="pure posterior conic extrapolated (NOT used: 1.1 mm thick at r 5)"); ax.plot(-r, backC(r), color="lightblue", lw=1, ls=":")
    for sgn, ang in ((1, a0), (-1, a1)):
        vis = rho <= LIMB; ax.fill_between(sgn * rho[vis], prof(F, ang)[vis], prof(Bk, ang)[vis], color="saddlebrown", alpha=0.55, label="IrisMorph pop. mean (render)" if sgn == 1 else None)
        ax.plot(sgn * rho, prof(F, ang), color="saddlebrown", lw=1); ax.plot(sgn * rho, prof(Bk, ang), color="saddlebrown", lw=1)
        if len(raws):
            ax.plot(sgn * rho, rawF.mean(0), "k:", lw=1.2, label=f"raw Meta OCT scans rp {RP:.2f}+-0.2 (n={len(raws)}), azim. mean" if sgn == 1 else None); ax.plot(sgn * rho, rawB.mean(0), "k:", lw=1.2)
        ax.plot(sgn * Ra, ant_l, "g-.", lw=1.2, label="ASOCT-MSDC iris (large-pupil third)" if sgn == 1 else None); ax.plot(sgn * Ra, post_l, "g-.", lw=1.2)
        ax.plot(sgn * ACD_r, back(ACD_r) + ACD_ref, "m^", label="ASOCT ACD profile (cornea back + ACD)" if sgn == 1 else None)
    ax.axvline(LIMB, color="gray", lw=.8); ax.axvline(-LIMB, color="gray", lw=.8); ax.text(LIMB, 0.2, " limbus 5.85", color="gray")
    ax.axvline(rpE, color="k", lw=.5, ls=":"); ax.axvline(-rpE, color="k", lw=.5, ls=":"); ax.text(rpE, 0.5, f" pupil {rpE:.2f}", fontsize=8)
    if LID is not None and "VERTICAL" in nm: ax.plot([LID], [front(LID)], "rv", ms=10, label=f"upper lid margin (BN f531, {LID:.2f} mm above pupil centre)"); ax.annotate("upper lid margin\n(BN f531, on the cornea)", (LID, front(LID)), (LID - 3.2, 0.6), color="r", fontsize=8, arrowprops=dict(arrowstyle="->", color="r"))
    ax.set_xlim(-6.6, 6.6); ax.set_ylim(5.0, -0.4); ax.set_aspect("equal"); ax.set_xlabel(f"mm ( {lab1} <-  -> {lab0} )"); ax.set_ylabel("depth behind the corneal apex (mm)"); ax.set_title(nm, fontsize=9); ax.grid(alpha=.3)
fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=3)
fig.suptitle(f"ANATOMY CHECK - the eye used in the renders: Pentacam population cornea + Meta OCT IrisMorph population mean at pupil r {rpE:.2f} mm", fontsize=11)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(pre + "_sections.png", dpi=110)
# ----- numbers
Fm, Bm = F.mean(0), Bk.mean(0); thk = Bm - Fm
def at(x, y, r): return float(np.interp(r, x, y))
rootF = at(rho, Fm, 5.85); pmF = Fm[0]
lineF = pmF + (rootF - pmF) * (rho - rho[0]) / (5.85 - rho[0]); m = rho <= 5.85; bow = float(np.max(lineF[m] - Fm[m]))   # + = bowed anteriorly
rows = [("cornea front apex R (mm)", Rf, 7.89, 0.27, "Pentacam population (by construction)"), ("cornea front Q", Qf, -0.23, 0.10, ""),
        ("cornea back apex R (mm)", Rb, 6.18, 0.25, ""), ("cornea back Q", Qb, -0.31, 0.15, ""), ("CCT (mm)", CCT, 0.55, 0.035, ""),
        ("ACD at r 0 (pupil-plane proxy: iris front at the pupil margin - cornea back at r 0)", pmF - back(0), 3.13, 0.35, "lens not modelled: the pupil margin depth stands in"),
        ("ACD at r 2 mm", np.nan, 2.87, 0.35, "inside the pupil (rp > 2): lens not modelled"),
        ("corneal normal thickness at r 4 (back blend)", float((back(4.0) - front(4.0)) / np.sqrt(1 + (4 / np.sqrt(Rf * Rf - (1 + Qf) * 16)) ** 2)), 0.64, 0.05, "lit. paracentral ~0.62-0.66"),
        ("corneal normal thickness at r 5.5", float((back(5.5) - front(5.5)) / np.sqrt(1 + (5.5 / np.sqrt(Rf * Rf - (1 + Qf) * 30.25)) ** 2)), 0.68, 0.05, "lit. peripheral ~0.65-0.70"),
        ("ACD at r 4 mm (iris front - cornea back)", at(rho, Fm, 4.0) - back(4.0), 1.68, 0.30, ""),
        ("ACD at r 5 mm", at(rho, Fm, 5.0) - back(5.0), 0.86, 0.25, ""),
        ("iris thickness 0.75 mm from the root (r 5.25)", at(rho, thk, 5.25), np.nan, 0.07, "lit. IT750 ~0.45 +- 0.07"),
        ("iris thickness 2 mm from the root (r 4.0)", at(rho, thk, 4.0), np.nan, 0.07, "lit. IT2000 ~0.50 +- 0.07"),
        ("iris max thickness", float(thk[m].max()), np.nan, 0.08, "lit. ITmax ~0.6-0.7"),
        ("iris bowing (front surface vs margin-root chord, + = anterior)", bow, np.nan, 0.1, "lit. ~0.1-0.2 +- 0.1"),
        ("limbus radius (mm)", LIMB, 5.85, 0.23, "HVID 11.7 +- 0.46")]
lit = {"iris thickness 0.75 mm from the root (r 5.25)": 0.45, "iris thickness 2 mm from the root (r 4.0)": 0.50, "iris max thickness": 0.65, "iris bowing (front surface vs margin-root chord, + = anterior)": 0.15}
out = [f"# ANATOMY CHECK numbers (pupil r {rpE:.2f} mm; model rp range {rpMin:.2f}-{rpMax:.2f}{' - EXTRAPOLATED' if RP > rpMax else ''})", "",
       "| quantity | model (render) | reference | lit. SD | model - ref | flag | note |", "|---|---|---|---|---|---|---|"]
for nm, mv, ref, sd, note in rows:
    if np.isnan(ref) and nm in lit: ref = lit[nm]
    d = mv - ref if np.isfinite(mv) and np.isfinite(ref) else np.nan; fl = "" if not np.isfinite(d) else ("**> 1 SD**" if abs(d) > sd else "ok")
    out.append(f"| {nm} | {mv:.3f} | {ref:.3f} | {sd:.3f} | {d:+.3f} | {fl} | {note} |" if np.isfinite(mv) else f"| {nm} | - | {ref:.3f} | {sd:.3f} | - | n/a | {note} |")
# model vs raw scans and ASOCT
for r in (3.5, 4.0, 4.5, 5.0, 5.5):
    s = f"| iris front/back at r {r}: model {at(rho, Fm, r):.2f}/{at(rho, Bm, r):.2f}"
    if len(raws): s += f"; raw Meta n={len(raws)} {at(rho, rawF.mean(0), r):.2f}/{at(rho, rawB.mean(0), r):.2f} (SD {at(rho, rawF.std(0), r):.2f}/{at(rho, rawB.std(0), r):.2f})"
    s += f"; ASOCT large {at(Ra, ant_l, r):.2f}/{at(Ra, post_l, r):.2f} |"; out.append(s)
out += ["", f"## up/down and +x/-x symmetry (front surface depth, mm; model = {os.path.basename(os.path.dirname(MODEL))}/{os.path.basename(MODEL)})", "| r (mm) | +y up | -y down | down - up | +x | -x | (+x) - (-x) | ASOCT large (azim. mean) |", "|---|---|---|---|---|---|---|---|"]
for r in (4.0, 4.5, 5.0, 5.5):
    v = {k: at(rho, prof(F, a), r) for k, a in (("u", np.pi / 2), ("d", 3 * np.pi / 2), ("px", 0.0), ("mx", np.pi))}
    out.append(f"| {r} | {v['u']:.2f} | {v['d']:.2f} | {v['d'] - v['u']:+.2f} | {v['px']:.2f} | {v['mx']:.2f} | {v['px'] - v['mx']:+.2f} | {at(Ra, ant_l, r):.2f} |")
open(pre + "_numbers.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
