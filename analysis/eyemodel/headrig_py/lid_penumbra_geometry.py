"""Item 2 derivation (2026-12-22): can the lid margin / tear meniscus cut DIRECT LED light from the iris seen just under the
border? BN rig geometry (geom_bn.py: camera + LEDs shifted 3 mm, cornea sphere r 7.89 at z -5.96 mm, eye centre origin).
Cornea modelled as ONE refracting sphere air -> aqueous (n 1.336; thin cornea ignored); iris plane at the rig's iris depth
(z = -11.85 mm, geom json iris_z_mm) and, as a check, 3.6 mm behind the apex.
Per frame column x (the pupil column and +-120 px) and depth d px below the measured border:
  camera ray through (x, y_border + d) -> cornea entry S -> refracted -> iris point I(d);
  for each LED: the cornea entry E whose refracted ray reaches I (Newton on the entry point);
  height of E above the lid CONTACT line (camera ray through the border pixel, on the cornea), measured along the meridian (mm):
  > 0 = E under the lid margin (direct light blocked), -h..0 = through the tear meniscus (h 0.25 mm), < -h = clear.
Prints, per LED, the d range (px) whose direct light enters above the contact line / through the meniscus.
usage: lid_penumbra_geometry.py input.json frame [frame ...]"""
import sys, json, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
N = 1.336; CC = np.array([0, 0, G.COR_Z]); RC = G.COR_R; H_MEN = 0.25
def hit_sphere(o, d, c, r):
    oc = o - c; b = d @ oc; disc = b * b - (oc @ oc - r * r); return None if disc < 0 else o + d * (-b - np.sqrt(disc))
def refract(d, n, eta):
    c = -n @ d; k = 1 - eta ** 2 * (1 - c ** 2); return None if k < 0 else eta * d + (eta * c - np.sqrt(k)) * n
def iris_point(px, py, zi):
    d = G.ray(px, py); S = hit_sphere(G.C, d, CC, RC); n = (S - CC) / RC; t = refract(d, n, 1 / N); return S, S + t * ((zi - S[2]) / t[2])
def entry_for(L, I, zi):
    """cornea point E such that the ray L->E refracted reaches I (2D Newton on E's (x, y), E on the sphere's front)"""
    def F(e):
        z = CC[2] - np.sqrt(max(RC ** 2 - (e[0] - CC[0]) ** 2 - (e[1] - CC[1]) ** 2, 1e-9)); E = np.array([e[0], e[1], z]); d = (E - L) / np.linalg.norm(E - L)
        t = refract(d, (E - CC) / RC, 1 / N); Q = E + t * ((zi - E[2]) / t[2]); return Q[:2] - I[:2], E
    e = I[:2].copy()
    for _ in range(30):
        f0, E = F(e); J = np.zeros((2, 2)); h = 1e-4
        for k in range(2): de = np.zeros(2); de[k] = h; J[:, k] = (F(e + de)[0] - f0) / h
        e = e - np.linalg.solve(J, f0)
        if np.linalg.norm(f0) < 1e-6: break
    return F(e)[1]
def elev(P): return np.arctan2(P[1] - CC[1], -(P[2] - CC[2]))   # meridian angle about the cornea centre
J = json.load(open(sys.argv[1])); FR = {f["frame"]: f for f in J["frames"]}
for f in map(int, sys.argv[2:]):
    fr = FR[f]
    for zi, lab in ((-11.85, "iris z -11.85 (rig)"), (-(13.85 - 3.6), "iris 3.6 mm behind apex")):
        print(f"f{f} {lab}")
        for xo in (0, -120, 120):
            x = fr["pupilX"] + xo; yb = float(np.interp(x, fr["lidX"], fr["lidY"])); Pb = hit_sphere(G.C, G.ray(x, yb), CC, RC); eb = elev(Pb)
            out = {}
            for nm, L in G.LEDS.items():
                hs = []
                for d in range(0, 81, 4):
                    S, I = iris_point(x, yb + d, zi); E = entry_for(L, I, zi); hs.append((d, RC * (elev(E) - eb)))
                hs = np.array(hs); blk = hs[hs[:, 1] > 0, 0]; men = hs[(hs[:, 1] <= 0) & (hs[:, 1] > -H_MEN), 0]
                out[nm] = f"E height at d=0: {hs[0, 1]:+.3f} mm, d=40: {hs[10, 1]:+.3f}; blocked d {blk.min() if len(blk) else '-'}..{blk.max() if len(blk) else '-'} px, meniscus d {men.min() if len(men) else '-'}..{men.max() if len(men) else '-'} px"
            print(f"  x {xo:+d}: " + " | ".join(f"{k}: {v}" for k, v in out.items()))
