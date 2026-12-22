"""Independent exact (finite) ray trace in Python through the ANALYTIC Pentacam cornea exactly as ForwardIris defines it
(front conic R 7.89 Q -0.23; back = conic R 6.18 Q -0.31 to r 2.5, blended to front + normal pachymetry -> 0.70 at r 5.85,
CCT 0.55; indices nC 1.369, nA 1.329), to check the C# code's numbers for the same surfaces (configs 'analytic_pentacam'),
plus paraxial two-surface results for both surface sets. usage: ray_validation_exact.py <ray_validation.json>"""
import sys, json, numpy as np
from scipy.optimize import brentq
J = json.load(open(sys.argv[1])); nC, nA, zP = J["nC"], J["nA"], J["pupilDepth"]
R, Q, R2, Q2, th, tL, b0 = 7.89, -0.23, 6.18, -0.31, 0.55, 0.70, 3.0
front = lambda r: (R - np.sqrt(max(0, R * R - (1 + Q) * r * r))) / (1 + Q)
def back(r):
    c = th + (R2 - np.sqrt(max(0, R2 * R2 - (1 + Q2) * r * r))) / (1 + Q2)
    if r <= b0 - 0.5: return c
    fs0 = b0 / np.sqrt(R * R - (1 + Q) * b0 * b0); sec0 = np.sqrt(1 + fs0 ** 2); c0 = th + (R2 - np.sqrt(R2 * R2 - (1 + Q2) * b0 * b0)) / (1 + Q2); t0 = (c0 - front(b0)) / sec0
    fs = r / np.sqrt(R * R - (1 + Q) * r * r); tN = t0 + (tL - t0) * np.clip((r - b0) / (5.85 - b0), 0, 1); p = front(r) + tN * np.sqrt(1 + fs * fs)
    u = np.clip((r - (b0 - 0.5)) / 1.0, 0, 1); w = u * u * (3 - 2 * u); return (1 - w) * c + w * p
def hit(o, d, surf):   # depth coordinate z_d = z + apex (posterior +); find t where o_z + t d_z - surf(r) = 0 by marching + brentq
    f = lambda t: (o[2] + t * d[2]) - surf(min(np.hypot(o[0] + t * d[0], o[1] + t * d[1]), 6.3))
    t0, f0 = 0.0, f(0.0)
    for t1 in np.arange(0.01, 200, 0.01):
        f1 = f(t1)
        if np.sign(f1) != np.sign(f0): return brentq(f, t0, t1, xtol=1e-12)
        t0, f0 = t1, f1
    return None
def normal(p, surf, h=1e-5):
    r = np.hypot(p[0], p[1]); g = (surf(r + h) - surf(max(r - h, 0))) / (2 * h if r > h else r + h); rad = np.array([p[0], p[1]]) / r if r > 1e-9 else np.zeros(2)
    n = np.array([-g * rad[0], -g * rad[1], 1.0]); return n / np.linalg.norm(n)
def refract(d, n, n1, n2):
    if d @ n > 0: n = -n
    eta = n1 / n2; ci = -d @ n; k = 1 - eta ** 2 * (1 - ci ** 2); return eta * d + (eta * ci - np.sqrt(k)) * n
def to_pupil_plane(o, d):
    try:
        v = _tpp(o, d); return v if np.isfinite(v) else 99.0
    except Exception: return 99.0
def _tpp(o, d):   # o, d in apex-depth coords (z = depth, camera at negative z)
    t = hit(o, d, front); p = o + t * d; d1 = refract(d, normal(p, front), 1.0, nC)
    t2 = hit(p + d1 * 1e-6, d1, back); p2 = p + d1 * (1e-6 + t2); d2 = refract(d1, normal(p2, back), nC, nA)
    t3 = (zP - p2[2]) / d2[2]; q = p2 + t3 * d2; return np.hypot(q[0], q[1])
out = {}
def bis(f, lo, hi, target):
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if f(m) < target: lo = m
        else: hi = m
    return 0.5 * (lo + hi)
for rp in (0.3, J["rp"]):
    h = bis(lambda h: to_pupil_plane(np.array([h, 0, -60.0]), np.array([0, 0, 1.0])), 0.0, 7.0, rp)
    ed = []
    for L in (30, 60, 120, 240):
        C = np.array([0, 0, -L]); x = bis(lambda x: to_pupil_plane(C, np.array([x, 0, L]) / np.hypot(x, L)), 0.0, 7.0, rp); ed.append((L, x / L))
    out[rp] = (h, ed)
# paraxial two-surface (pupil imaged outward)
def parax(R1, R2, t):
    refr = lambda n1, n2, Rr, u: n2 / ((n2 - n1) / Rr + n1 / u)
    u1 = -(zP - t); v1 = refr(nA, nC, -R2, u1); u2 = v1 - t; v2 = refr(nC, 1.0, -R1, u2); return -v2, (nA / nC) * (v1 / u1) * nC * (v2 / u2)
S = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scan_eye/meta/080187a6d4be_014/numbers.json"))
res = dict(python_exact_pentacam={str(k): dict(h_inf=v[0], M=v[0] / k, edges=v[1]) for k, v in out.items()}, paraxial_pentacam=parax(R, R2, th),
           paraxial_scan=parax(S["cornea_front"]["R"], S["cornea_back"]["R"], S["cct"]), paraxial_scan_Rq023=parax(S["cornea_front"]["R_at_Q_minus023"], S["cornea_back"]["R"], S["cct"]))
def depth_fit(edges, rp):
    E = np.array(edges, float); A = np.c_[np.ones(len(E)), -E[:, 1]]; hE, zE = np.linalg.lstsq(A, E[:, 1] * E[:, 0], rcond=None)[0]; return hE / rp, zE
for c in J["configs"]: c["fit_M_zE"] = depth_fit(c["edges"], c["rp"])
for k, v in out.items(): res["python_exact_pentacam"][str(k)]["fit_M_zE"] = depth_fit(v[1], k)
res["code_configs"] = J["configs"]
json.dump(res, open(sys.argv[1].replace(".json", "_exact.json"), "w"), indent=1)
for c in J["configs"]: print("CODE", c["surfaces"], c["rp"], "M_inf %.4f" % (c["h_inf"] / c["rp"]), "fit M %.4f zE %.3f" % tuple(c["fit_M_zE"]))
for k, v in res["python_exact_pentacam"].items(): print("PY exact pentacam", k, "M_inf %.4f" % v["M"], "fit M %.4f zE %.3f" % tuple(v["fit_M_zE"]))
print("paraxial pentacam zE %.3f M %.4f" % res["paraxial_pentacam"], "| paraxial scan zE %.3f M %.4f" % res["paraxial_scan"], "| scan with R(Q=-0.23) zE %.3f M %.4f" % res["paraxial_scan_Rq023"])
