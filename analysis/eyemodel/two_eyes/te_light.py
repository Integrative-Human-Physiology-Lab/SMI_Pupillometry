"""TWO_EYES: how much light does the OTHER unit add to the left eye (BN_070622 LEFT, mean seat of the hour)?
Sources: own temporal / nasal LED, other unit's nasal / temporal LED (parts/geometry.json; frames parallel, SEP apart).
All four LEDs equal (same part, same drive). Beam models (each LED): 'apex' = aimed at its own eye's corneal apex, cos^n with half
power 25 deg (the Unity rig); 'back' = facing straight back (+z, normal to the goggle front), half power 25 deg; 'back_lamb' = facing
back, Lambertian. Irradiance at a surface point E = I(theta) cos(incidence) / d^2, x 0 if the Gawain nose blocks the ray.
Glint brightness of a P1 reflection: ~ rho(incidence) I(theta toward the specular point) / d^2 (convex-mirror image; R and the
camera distance cancel in the ratio). Writes parts/light.json"""
import json, pickle, numpy as np
import te_core as C, te_nose as N
rig = C.rig; G = json.load(open(C.OUT + "parts/geometry.json")); SEP = G["S_mm"]
R = pickle.load(open(C.OUT + "parts/rays_shared.pkl", "rb")); d = R["BN_070622_L"]
T = np.r_[np.median(d["P"][:, 2:4], 0), 0] + np.median(d["dz"]) * C.M.FW
own_T = np.array(d["Lt"]); own_N = np.array(G["LED_nasal_L"]); oth_N = np.array(G["sources"]["L"])
oth_T = np.array(G["LED_temporal_R_in_L"])
eyeR = np.array([-SEP, 0, 0]) + np.array([-1, 1, 1]) * (np.r_[G["seat_R_T"][:2], 0] + G["seat_R_T"][2] * C.M.FW * np.array([-1, 1, 1]))
apexL = T + np.array([0, 0, -13.85]); apexR = eyeR + np.array([0, 0, -13.85])
LEDS = dict(own_T=(own_T, apexL), own_N=(own_N, apexL), other_N=(oth_N, apexR), other_T=(oth_T, apexR))
def n_of(half): return np.log(0.5) / np.log(np.cos(np.radians(half)))
def beam(L, aim_pt, P, model):
    v = P - L; v /= np.linalg.norm(v)
    a = (aim_pt - L) / np.linalg.norm(aim_pt - L) if model == "apex" else np.array([0, 0, 1.0])
    c = float(v @ a)
    if c <= 0: return 0.0
    return c ** (1.0 if model == "back_lamb" else n_of(25))
def fresnel(ci, n=1.376):
    st = np.sqrt(max(0, 1 - ci * ci)) / n; ct = np.sqrt(1 - st * st); rs = ((ci - n * ct) / (ci + n * ct)) ** 2; rp = ((ct - n * ci) / (ct + n * ci)) ** 2; return 0.5 * (rs + rp)
mid = -(G["IOD_BN_assumed"]) / 2 + T[0]
def visible(P, L):
    m, _ = N.margin((P - T)[None], (L - T)[None], mid=mid - T[0], skip_mm=1.0); return m[0] <= 0, float(m[0])
# surface points of the left eye (globe frame + seat T): sclera sphere r 12 at +-50/65 deg from the axis, the corneal apex (iris proxy)
pts = {"nasal_sclera_65": (-np.sin(np.radians(65)), 0, -np.cos(np.radians(65))), "nasal_sclera_50": (-np.sin(np.radians(50)), 0, -np.cos(np.radians(50))),
       "temporal_sclera_50": (np.sin(np.radians(50)), 0, -np.cos(np.radians(50))), "temporal_sclera_65": (np.sin(np.radians(65)), 0, -np.cos(np.radians(65)))}
out = dict(seat_T=T.tolist(), midline_x=mid, nose="Gawain (blocks the cross ray in BN's seat?) and 'flat' = no nose", points={}, glints={})
for model in ("apex", "back", "back_lamb"):
    for nose in ("gawain", "flat"):
        key = model + "/" + nose; E = {}
        for pn, nv in pts.items():
            nv = np.array(nv); P = T + 12 * nv; row = {}
            for ln, (L, aim) in LEDS.items():
                v = L - P; dd = np.linalg.norm(v); ci = float(v @ nv / dd); vis = visible(P, L)[0] if nose == "gawain" else True
                row[ln] = (beam(L, aim, P, model) * max(ci, 0) / dd ** 2) if vis else 0.0
            tot_own = row["own_T"] + row["own_N"]; E[pn] = dict(rel_to_own=dict(other_N=row["other_N"] / tot_own if tot_own else None, other_T=row["other_T"] / tot_own if tot_own else None), own_N_over_own_T=row["own_N"] / row["own_T"] if row["own_T"] else None, raw=row)
        out["points"][key] = E
        # glints: N2 (other_N) vs N (own_N) brightness at the mean seat
        g = {}
        for ln in ("own_N", "other_N"):
            L, aim = LEDS[ln]; sel = np.zeros(len(d["P"]), bool); sel[:200] = True
            _, Sp, nn = C.glint_px(dict(P=d["P"], dz=d["dz"], pose=d["pose"]), L, sel); Sp, nn = Sp.mean(0), nn.mean(0); nn /= np.linalg.norm(nn)
            v = L - Sp; dd = np.linalg.norm(v); ci = float(v @ nn / dd); vis = visible(Sp, L) if nose == "gawain" else (True, None)
            g[ln] = dict(value=(fresnel(ci) * beam(L, aim, Sp, model) / dd ** 2) if vis[0] else 0.0, dist_mm=dd, incidence_deg=float(np.degrees(np.arccos(ci))), nose_margin=vis[1])
        g["N2_over_N"] = g["other_N"]["value"] / g["own_N"]["value"] if g["own_N"]["value"] else None; out["glints"][key] = g
        print(key, "N2/N %.4f" % (g["N2_over_N"] or 0), "margins", g["own_N"]["nose_margin"], g["other_N"]["nose_margin"], {k: {kk: (round(vv, 4) if vv is not None else None) for kk, vv in v["rel_to_own"].items()} for k, v in E.items()}, flush=True)
json.dump(out, open(C.OUT + "parts/light.json", "w"), indent=1)
