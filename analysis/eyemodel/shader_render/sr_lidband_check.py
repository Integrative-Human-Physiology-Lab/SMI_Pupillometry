"""numpy mirror of UNITY_PORTS/04 LidContactShadow.hlsl (same iteration), checked against band_physics/derivation.json:
the LED shadow edge (50 % of the LED-only visibility) on the iris plane below the lid contact B, for the five BN gaps.
Geometry as band_physics: sphere cornea R 7.89 (Q 0), apex z -13.85 (eye-local), n 1.3375, iris plane apex + 3.6 mm, horizontal
contact line at the elevation phi of each gap; LEDs = the refit LEDs of the Unity export (eye-local = rig - eye position). CPU."""
import os, json, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import eyeoptics as EO
sc = EO.SC.Scene(); E0 = np.array(sc.js["eye"]["pos"]); L = {l["name"]: l for l in sc.leds()}
LEDS = [(L[k]["pos"] - E0, L[k]["axis"], L[k]["cd"]) for k in ("LED_temporal [refit]", "LED_nasal [refit]")]
R, Q, AZ, N = 7.89, 0.0, -13.85, 1.3375; ZI = AZ + 3.6; NEXP = np.log(0.5) / np.log(np.cos(np.radians(25)))

def refract(d, n, eta):
    c = -np.dot(d, n); k = 1 - eta * eta * (1 - c * c)
    return None if k < 0 else EO.unit(eta * d + (eta * c - np.sqrt(k)) * n)
def exit_(X, u):
    p = X - np.array([0, 0, AZ]); qa = u @ u + Q * u[2] ** 2; qb = 2 * (p @ u + Q * p[2] * u[2] - R * u[2]); qc = p @ p + Q * p[2] ** 2 - 2 * R * p[2]
    disc = qb * qb - 4 * qa * qc
    if disc < 0: return None, None
    t = (-qb + np.sqrt(disc)) / (2 * qa); q = p + t * u; n = EO.unit(2 * q + np.array([0, 0, 2 * Q * q[2] - 2 * R]))
    return t, (-n if n[2] > 0 else n)
def vis(X, w, yc, soft):
    u = w.copy(); E = X
    for k in range(4):
        t, nO = exit_(X, u)
        if t is None: return 1.0
        E = X + t * u; wo = refract(u, -nO, N)
        if wo is None: return 0.0
        if np.hypot(E[0], E[1]) > 6.0: return 0.0
        u = EO.unit(u + (w - wo) / N)
    x = np.clip((yc - E[1] + soft) / (2 * soft), 0, 1); return x * x * (3 - 2 * x)
def band(y, yc, soft=0.04):
    X = np.array([0.0, y, ZI]); V = W = 0
    for P, ax, cd in LEDS:
        d = P - X; r2 = d @ d; ct = max(0, -EO.unit(d) @ EO.unit(ax)); wgt = cd * ct ** NEXP / r2
        V += wgt * vis(X, EO.unit(d), yc, soft); W += wgt
    return V / W
D = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/band_physics/derivation.json"))
out = []
for r in D["rows"]:
    ph = np.radians(r["phi_deg"]); yB = R * np.sin(ph)
    ys = np.arange(yB - 1.5, yB + 0.01, 0.005); v = np.array([band(y, yB) for y in ys])
    i = np.where(v >= 0.5)[0]; y50 = ys[i[-1]] if len(i) else np.nan          # lowest y still lit is below; the edge = last crossing
    # edge: from below (lit) going up toward B, the first y where V drops below 0.5
    lit = v >= 0.5; j = np.argmax(~lit[::-1][::-1] & (np.arange(len(v)) > np.argmax(lit))) if lit.any() else 0
    cross = [ys[k] for k in range(1, len(v)) if lit[k - 1] and not lit[k]]
    s = yB - cross[0] if cross else np.nan
    out.append(dict(gap_px=r["gap_px"], phi=r["phi_deg"], s_LED50_port_mm=round(float(s), 3), s_LED50_band_physics_mm=r["s_LED50_mm"]))
    print(out[-1], flush=True)
json.dump(out, open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/UNITY_PORTS/04_lid_band_contact_shadow/check_vs_band_physics.json", "w"), indent=1)
