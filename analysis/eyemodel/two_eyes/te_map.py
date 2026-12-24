"""TWO_EYES: 'what the left cornea sees' - az/el map of every candidate source seen from the BN_070622 LEFT eye (mean pose of the
hour), with the observed source directions of every corneal spot (inverse specular rays: T, N, medium M, N2, the 8 o'clock spot S),
the Gawain nose/face silhouette, and the OTHER (right) unit's LEDs, hot-mirror plate and camera placed by the two-eye geometry.
Also the top view (x-z) of both eyes, both units and the nose. Writes TWO_EYES/fig/MAP_LEFT_CORNEA.png, fig/TOP_VIEW.png and
parts/map.json. Usage: python te_map.py <geometry json (parts/geometry.json)>"""
import sys, json, pickle, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import te_core as C, te_nose as N
rig = C.rig
G = json.load(open(sys.argv[1] if len(sys.argv) > 1 else C.OUT + "parts/geometry.json"))
SEP = G["S_mm"]; RNL = G["r_nasal_L"]; RNR = G["r_nasal_R"]
R = pickle.load(open(C.OUT + "parts/rays_shared.pkl", "rb")); d = R["BN_070622_L"]
RREL = np.array(G["R_rel"]); O_ROT = np.array([0, 0, rig.COR_Z])
def to_left(p):
    """right-unit frame point (mirrored anatomical) -> left-unit (shell) frame: undo R_rel, mirror about the midplane (units SEP apart)"""
    q = RREL.T @ (np.asarray(p, float) - O_ROT) + O_ROT; return np.array([-SEP - q[0], q[1], q[2]])
def plate(D, side="L"):
    """hot-mirror plate outline (42 x 48 mm) in its unit frame: centre on the camera axis D mm from the virtual camera, yawed 45 deg
    toward the temporal real camera (HOT_MIRROR PROPOSED_MIRROR_PARAMS: lens-to-plate 20-40 mm)"""
    c = rig.C0 + D * rig.FW; nrm = np.array([1.0, 0, 1.0]) / np.sqrt(2); u = np.array([1.0, 0, -1.0]) / np.sqrt(2); v = np.array([0, 1.0, 0])
    return np.array([c + a * 21 * u + b * 24 * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]), c, nrm
def line_dir(Lnasal, r):
    """point at distance r on the nasal LED's locus: the shared fit's line of sight from the cornea centre (fixed direction)"""
    cc = np.array([0, 0, rig.COR_Z]); u = (Lnasal - cc) / np.linalg.norm(Lnasal - cc); t = np.roots([1, 2 * (u @ cc), cc @ cc - r * r]).real.max(); return cc + t * u
SL = json.load(open(C.OUT + "../RIG_REFIT/parts/L_shared.json")); SR = json.load(open(C.OUT + "../RIG_REFIT/parts/R_shared.json"))
LtL, LnL = np.array(G["LED_temporal_L"]), np.array(G["LED_nasal_L"]); LtR, LnR = np.array(G["LED_temporal_R"]), np.array(G["LED_nasal_R"])
EYE = d["S"].mean(0)   # mean N2 specular point ~ where the light lands; az/el below are FROM THIS POINT
def ae(p): v = np.asarray(p, float) - EYE; v = v / np.linalg.norm(v, axis=-1, keepdims=True); return np.degrees(np.arctan2(-v[..., 0], -v[..., 2])), np.degrees(np.arcsin(v[..., 1]))
# observed source directions (inverse rays) for every spot of BN_070622_L: T, N from the main glints; N2 measured; S = N + (18, 27) px
fr = dict(P=d["P"], dz=d["dz"], pose=d["pose"], N2=None)
def obs_dir(px):
    T_, ax, cc = C.eye_geom(d["P"], d["dz"]); v = C.ray_dirs(px, d["pose"]["m"], d["pose"].get("roll", 0.0)); o = rig.C0; oc = o - cc
    b = (v * oc).sum(1); c = (oc * oc).sum(1) - rig.COR_R ** 2; t = -b - np.sqrt(np.maximum(b * b - c, 0)); S = o + t[:, None] * v; n = (S - cc) / rig.COR_R
    r = v - 2 * (v * n).sum(1, keepdims=True) * n; a, e = C.azel_from(r); return float(np.median(a)), float(np.median(e))
obs = dict(T=obs_dir(d["GT"]), N=obs_dir(d["GN"]), S_8oclock=obs_dir(d["GN"] + np.array([18.0, 27.0])), N2=obs_dir(np.where(np.isfinite(d["n2"][:, :2]), d["n2"][:, :2], d["GN"] + [64, -1])))
med = np.load(C.RR + "glints/BN_070622_L_med.npz");
cands = dict(own_T=ae(LtL), own_N=ae(LnL), other_N=ae(to_left(LnR)), other_T=ae(to_left(LtR)))
# face silhouette: for a grid of directions, does a ray from EYE hit the skin within 90 mm?
AZ, EL = np.meshgrid(np.arange(20, 100.1, 0.5), np.arange(-30, 30.1, 0.5)); dirs = np.stack([-np.sin(np.radians(AZ)) * np.cos(np.radians(EL)), np.sin(np.radians(EL)), -np.cos(np.radians(AZ)) * np.cos(np.radians(EL))], -1).reshape(-1, 3)
mid = np.median(d["P"][:, 2]) - G["IOD_BN_assumed"] / 2   # BN's midline: IOD 63 (no right-eye recording of BN_070622) from her left-eye seat
blocked = np.zeros(len(dirs), bool)
for i0 in range(0, len(dirs), 2000):
    dd = dirs[i0:i0 + 2000]; L = EYE + 90 * dd; m, _ = N.margin(np.repeat(EYE[None], len(dd), 0), L, mid=mid, nose_only=14.0); blocked[i0:i0 + 2000] = m > 0
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.contourf(AZ, EL, blocked.reshape(AZ.shape), levels=[0.5, 1.5], colors=["#d9c2a8"], alpha=0.8)
ax.text(82, -25, "Gawain's NOSE (within 14 mm of the midline,\nmidline at %.1f mm): blocks" % mid, fontsize=8, color="#7a5a3a")
for D, ls in ((20, ":"), (28, "-"), (40, "--")):
    pl, c, nrm = plate(D); plR = np.array([to_left(p) for p in pl]); a, e = ae(plR); ax.plot(a, e, ls, color="tab:purple", lw=1.2, label="other unit's hot-mirror plate, lens-plate %d mm" % D)
    a, e = ae(pl); ok = a < 100; ax.plot(np.where(ok, a, np.nan), e, ls, color="grey", lw=0.8)
for k, (a, e) in cands.items(): ax.plot(a, e, "o", ms=9, mfc="none", mew=2, color={"own_T": "tab:blue", "own_N": "tab:green", "other_N": "tab:red", "other_T": "tab:orange"}[k]); ax.annotate(k.replace("_", " ") + " LED", (a, e), (6, 6), textcoords="offset points", fontsize=8)
for k, (a, e) in obs.items(): ax.plot(a, e, "x", ms=10, mew=2.5, color="k"); ax.annotate("observed " + k, (a, e), (6, -12), textcoords="offset points", fontsize=8, weight="bold")
ax.set_xlabel("azimuth from the left cornea (deg, + = nasal)"); ax.set_ylabel("elevation (deg)"); ax.set_xlim(-75, 100); ax.set_ylim(-30, 30); ax.invert_xaxis(); ax.grid(alpha=0.3)
ax.set_title("BN_070622 LEFT: what the cornea sees (units %.1f mm apart, nasal LEDs at %.0f / %.0f mm)\nx = source direction of each observed corneal spot (inverse specular ray), o = modelled sources" % (SEP, RNL, RNR), fontsize=10)
ax.legend(fontsize=7, loc="lower left"); fig.tight_layout(); fig.savefig(C.OUT + "fig/MAP_LEFT_CORNEA.png", dpi=130)
json.dump(dict(geometry=G, observed_dirs=obs, model_dirs={k: [float(a), float(e)] for k, (a, e) in cands.items()}, from_point=EYE.tolist(), midline_x=mid), open(C.OUT + "parts/map.json", "w"), indent=1)
print(json.dumps(dict(observed=obs, model={k: [round(float(a), 1), round(float(e), 1)] for k, (a, e) in cands.items()})))
