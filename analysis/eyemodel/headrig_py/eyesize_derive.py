"""Step 1 derivation (2026-12-22): why the anatomical eye renders small in the BN f200 view, from the rig geometry + the
cornea optics alone (no render). Rig (lash_multiframe_geom.json): camera 86 mm from the eye centre on the axis, vfov
12.933 deg, H 1080 -> f_px; apex 13.85 mm in front of the centre. Cornea: analytic Pentacam surfaces + 950 nm indices exactly
as ForwardIris (front conic R 7.89 Q -0.23; back conic R 6.18 Q -0.31, CCT 0.55, blended to 0.70 mm normal thickness at the
limbus; nC 1.369, nA 1.329). Iris: pupil margin depth from the .irm model (mean of front/back at the margin ring).
Prints: picture radius of the pupil margin (a) without refraction (what the raster job rendered), (b) through the cornea
(entrance pupil = what the camera really sees); the sclera-opening limbus radius; and the true pupil radius that puts BN
f200's pupil (255.2 px) at its picture size. usage: eyesize_derive.py out.json"""
import sys, json, struct, numpy as np
from scipy.optimize import brentq
G = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor/lash_multiframe_geom.json"))
fpx = 1080 / 2 / np.tan(np.radians(G["vfov"] / 2)); CAM = 86.0; APEX = 13.85; L = CAM - APEX   # fpx in PICTURE px (1451 x 1080): the geom json W/H are the last render size
R, Q, R2, Q2, TH, B0, TL = 7.89, -0.23, 6.18, -0.31, 0.55, 3.0, 0.70; nC, nA = 1.369, 1.329
def front(r): return (R - np.sqrt(max(0, R * R - (1 + Q) * r * r))) / (1 + Q)
def back(r):
    c = TH + (R2 - np.sqrt(max(0, R2 * R2 - (1 + Q2) * r * r))) / (1 + Q2)
    if r <= B0 - 0.5: return c
    r0 = B0; fs0 = r0 / np.sqrt(R * R - (1 + Q) * r0 * r0); sec0 = np.sqrt(1 + fs0 ** 2)
    c0 = TH + (R2 - np.sqrt(R2 * R2 - (1 + Q2) * r0 * r0)) / (1 + Q2); t0 = (c0 - front(r0)) / sec0
    fs = r / np.sqrt(max(1e-6, R * R - (1 + Q) * r * r)); tN = t0 + (TL - t0) * np.clip((r - r0) / (5.85 - r0), 0, 1)
    p = front(r) + tN * np.sqrt(1 + fs * fs); x = np.clip((r - (r0 - .5)) / 1.0, 0, 1); w = x * x * (3 - 2 * x); return c + (p - c) * w
def hit(surf, o, d):   # 2D meridian (x = radial, s = depth behind apex); march + bisection
    f = lambda t: (o[1] + d[1] * t) - surf(abs(o[0] + d[0] * t)); t0 = 1e-6; f0 = f(t0); t = t0
    while t < 200:
        t1 = t + 0.05; f1 = f(t1)
        if np.sign(f1) != np.sign(f0):
            tt = brentq(f, t, t1, xtol=1e-10); p = o + d * tt; r = p[0]; h = 1e-5
            g = (surf(abs(r) + h) - surf(max(0, abs(r) - h))) / (2 * h) * np.sign(r if r != 0 else 1); n = np.array([-g, 1.0]); return p, n / np.linalg.norm(n)
        t, f0 = t1, f1
    return None, None
def refr(d, n, n1, n2):
    if d @ n < 0: n = -n
    eta = n1 / n2; ci = d @ n; k = 1 - eta * eta * (1 - ci * ci); return eta * d + (-eta * ci + np.sqrt(k)) * n * 1  # n points with d
def trace(ax):   # camera ray through apex-plane height ax -> (point, dir) in the aqueous
    o = np.array([0.0, -L]); d = np.array([ax, L]); d /= np.linalg.norm(d)
    p1, n1 = hit(front, o, d); d1 = refr(d, n1, 1.0, nC); d1 /= np.linalg.norm(d1)
    p2, n2 = hit(back, p1 + d1 * 1e-6, d1); d2 = refr(d1, n2, nC, nA); return p2, d2 / np.linalg.norm(d2)
def pic_r_refr(r, s):   # picture radius (px) of a point at radius r, depth s behind the apex, seen through the cornea
    def err(ax): p, d = trace(ax); return p[0] + d[0] * (s - p[1]) / d[1] - r
    ax = brentq(err, 1e-4, 7.5); return fpx * ax / L
def pic_r_straight(r, s): return fpx * r / (L + s)
# person model margin depth vs rp
def irm(path):
    b = open(path, "rb").read(); NA, NS, DEG, K = struct.unpack("<4i", b[4:20]); RROOT, rmin, rmax = struct.unpack("<3f", b[20:32]); Gn = NA * NS
    a = np.frombuffer(b[32:32 + 4 * 2 * (DEG + 1) * Gn], "<f4"); cF = a[:(DEG + 1) * Gn].reshape(DEG + 1, NA, NS); cB = a[(DEG + 1) * Gn:].reshape(DEG + 1, NA, NS)
    dep = lambda c, rp: sum(c[k] * rp ** k for k in range(DEG + 1)); return (rmin, rmax), lambda rp: float(np.mean(0.5 * (dep(cF, rp)[:, 0] + dep(cB, rp)[:, 0])))
out = {"f_px": fpx, "cam_to_apex_mm": L}
for nm, path, rps in (("raw_scan", "models/raw_080187a6d4be_014.irm", None), ("person_fe0de3e85a7a", "models_person/person_fe0de3e85a7a.irm", None)):
    (rmin, rmax), md = irm("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/" + path)
    rows = []
    for rp in sorted(set([rmin, rmax] + list(np.arange(np.ceil(rmin * 10) / 10, rmax, 0.2)))):
        s = md(rp); a0 = pic_r_straight(rp, s); a1 = pic_r_refr(rp, s); rows.append([round(rp, 3), round(s, 3), round(a0, 1), round(a1, 1), round(a1 / a0, 4)])
    out[nm] = {"range": [rmin, rmax], "rp_depth_px_norefr_px_refr_ratio": rows}
    print(nm, "rp mm, margin depth mm, px no refraction, px through cornea, ratio"); [print("  ", r) for r in rows]
    if rmax > rmin:
        f = lambda rp: pic_r_refr(rp, md(rp)) - 255.2; rpB = brentq(f, rmin, rmax); out[nm]["rp_for_BN_f200_255px"] = rpB; print("  true pupil radius for BN f200 (255.2 px):", round(rpB, 3), "mm")
out["limbus_sclera_opening_px"] = pic_r_straight(6.12, 2.69); out["limbus_6.12_at_2.0mm_px"] = pic_r_straight(6.12, 2.0)
print("sclera-opening limbus (r 6.12 at 2.69 mm, on the surface: not refracted): %.1f px; framing target 393.7 px (6.12 mm at 2.0 mm)" % out["limbus_sclera_opening_px"])
json.dump(out, open(sys.argv[1], "w"), indent=1)
