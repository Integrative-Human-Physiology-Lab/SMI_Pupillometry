"""TWO_EYES: top view (x-z, shell = LEFT unit frame, mm) of the fitted two-eye geometry: both eyes (globe r 12, cornea), both units'
LEDs (nasal at the N2-derived distance; the old shared fit's 90 / 83 mm marked), plates (lens-plate 28 mm), virtual cameras, the
Gawain nose at eye height (y 0 +- 1 mm, mirrored; BN-seat midline), the cross rays (each unit's nasal LED -> the other eye's N2 glint)
and the measured N2 rays of the left eyes (inverse specular, 5 recordings). Writes fig/TOP_VIEW.png"""
import json, pickle, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import te_core as C, te_nose as N
rig = C.rig; G = json.load(open(C.OUT + "parts/geometry.json")); SEP = G["S_mm"]; Rr = np.array(G["R_rel"]); O = np.array([0, 0, rig.COR_Z])
R = pickle.load(open(C.OUT + "parts/rays_shared.pkl", "rb"))
def R2L(p): q = Rr.T @ (np.asarray(p, float) - O) + O; return np.array([-SEP - q[0], q[1], q[2]])
SL = json.load(open(C.RR + "parts/L_shared.json")); SR = json.load(open(C.RR + "parts/R_shared.json"))
fig, ax = plt.subplots(figsize=(11, 8))
Z = N.height_field(); xs = N.X0 + (np.arange(Z.shape[1]) + 0.5) * N.CELL; iy = slice(int((-1 - N.Y0) / N.CELL), int((1 - N.Y0) / N.CELL)); zs = np.min(Z[iy], 0)
shift = (np.median(R["BN_070622_L"]["P"][:, 2]) - G["IOD_BN_assumed"] / 2) - N.MID   # BN's midline (IOD 63) instead of Gawain's
ok = np.isfinite(zs); ax.fill_between(xs[ok] + shift, zs[ok], 15, color="#d9c2a8", alpha=0.8, label="Gawain skin at eye height (mirrored), BN midline")
for c, lab in ((np.zeros(3), "left eye"), (R2L(np.zeros(3)), "right eye (seat = mirror of the left)")):
    ax.add_patch(plt.Circle((c[0], c[2]), 12, fill=False, color="k")); ax.add_patch(plt.Circle((c[0], c[2] + rig.COR_Z), rig.COR_R, fill=False, color="tab:blue")); ax.text(c[0] - 6, c[2] + 15, lab, fontsize=8)
pts = dict(L_T=np.array(G["LED_temporal_L"]), L_N=np.array(G["LED_nasal_L"]), R_T=np.array(G["LED_temporal_R_in_L"]), R_N=np.array(G["LED_nasal_R_in_L"]))
old = dict(L_N=np.array(SL["LED_nasal"]), R_N=R2L(np.array(SR["LED_nasal"])))
for k, p in pts.items(): ax.plot(p[0], p[2], "o", ms=9, color={"L_T": "tab:blue", "L_N": "tab:green", "R_T": "tab:orange", "R_N": "tab:red"}[k]); ax.annotate(k.replace("_", " unit ") + " LED", (p[0], p[2]), (5, -12), textcoords="offset points", fontsize=8)
for k, p in old.items(): ax.plot(p[0], p[2], "s", ms=7, mfc="none", color="grey"); ax.annotate("old shared fit %s (%.0f mm)" % (k, np.linalg.norm(p - (0 if k == "L_N" else R2L(np.zeros(3))))), (p[0], p[2]), (5, 5), textcoords="offset points", fontsize=7, color="grey")
for side, cam in (("L", rig.C0), ("R", R2L(rig.C0))):
    ax.plot(cam[0], cam[2], "k^", ms=8); ax.annotate("virtual camera " + side, (cam[0], cam[2]), (5, 5), textcoords="offset points", fontsize=7)
    c = rig.C0 + 28 * rig.FW; u = np.array([1.0, 0, -1.0]) / np.sqrt(2); e = np.array([c - 21 * u, c + 21 * u])
    if side == "R": e = np.array([R2L(q) for q in e])
    ax.plot(e[:, 0], e[:, 2], "-", color="tab:purple", lw=2)
src = {k: np.array(v) for k, v in G["sources"].items()}
for rid in ("BN_070622_L", "KC_070222_L", "ML_070222_L", "NS_071322_L"):
    d = R[rid]; S = d["S"].mean(0); r = d["r"].mean(0); r = r / np.linalg.norm(r); ax.plot([S[0], S[0] + 70 * r[0]], [S[2], S[2] + 70 * r[2]], "-", lw=0.8, alpha=0.7)
    ax.annotate(rid[:2], (S[0] + 70 * r[0], S[2] + 70 * r[2]), fontsize=7)
ax.plot([src["L"][0], -4], [src["L"][2], -13], "r--", lw=1.5, label="cross ray: right unit's nasal LED -> left cornea (N2 of the left eye)")
eR = R2L(np.array([-4.0, 0, -13])); ax.plot([pts["L_N"][0], eR[0]], [pts["L_N"][2], eR[2]], "g--", lw=1.5, label="cross ray: left unit's nasal LED -> right cornea")
ax.set_aspect("equal"); ax.set_xlim(-110, 40); ax.set_ylim(-95, 20); ax.invert_yaxis(); ax.invert_xaxis(); ax.grid(alpha=0.3)
ax.set_xlabel("x (mm, left unit frame; + = subject's left / temporal of the left eye)"); ax.set_ylabel("z (mm; - = toward the camera / forward)")
ax.set_title("Two-eye geometry (top view from above; the subject faces UP the page, toward the cameras; skin = Gawain at eye height)\nunits %.0f mm apart (IOD prior), nasal LEDs %.0f mm from each eye; thin lines = measured N2 rays of the left eyes" % (SEP, G["r_nasal_L"]), fontsize=10)
ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(C.OUT + "fig/TOP_VIEW.png", dpi=120)
