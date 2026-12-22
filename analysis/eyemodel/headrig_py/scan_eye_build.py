"""ONE real eye from ONE Meta OCT scan (refraction-corrected point cloud; np.load allow_pickle=False; untrusted data):
labels 3 = cornea front, 2 = cornea back, 4/5 = iris front/back, 6 = sclera. Steps:
 1 apex frame (sphere fit of the front), level to the eye's own axis (iris-root plane, as level_grids.py, applied to ALL
   surfaces), then refit the front as a conic with free apex (x0, y0, z0) -> exact apex frame; back conic on the same axis.
 2 cornea front/back meshes (polar grid 360 x 131, r 0-6.5 mm, 0.05 mm radial): bin medians + 3x3 median (noise); beyond
   the scan's field of view the front continues on its own conic (edge residual fading over 0.5 mm), the back follows the
   front + a normal pachymetry rising from the scan's edge thickness to 0.70 mm at the limbus. -> OBJ (apex frame, mm,
   groups cornea_front / cornea_back) for ScanEye (raster + photon trace).
 3 iris front/back -> static raw IrisMorph .irm (as raw_iris_irm.py, but in this levelled apex frame).
 4 limbus = circle fit to the sclera's inner edge (innermost sclera point per 5 deg).
 5 numbers vs population (Pentacam / ASOCT / literature) -> json + md.
usage: scan_eye_build.py <point_cloud.npy> <out_dir> <irm_out>"""
import sys, os, json, struct, numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter as _mf
def median_filter(G, size=3, mode=None):   # wrap in angle (axis 0), nearest in radius
    p = size // 2; Gp = np.concatenate([G[-p:], G, G[:p]], axis=0); return _mf(Gp, size=size, mode="nearest")[p:-p]
src, od, irm_out = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
a = np.load(src, allow_pickle=False); L = a[:, 3].astype(int); P0 = a[:, :3]
def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]; s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]; C = s[:3]; return C, np.sqrt(s[3] + C @ C)
C, R = fit_sphere(P0[L == 3]); apex = C + np.array([0, 0, R])
D = np.c_[P0[:, 0] - apex[0], P0[:, 1] - apex[1], apex[2] - P0[:, 2]]   # x, y, depth (+posterior)
# pupil centre (inner iris edge) and root-ring levelling
def pupil(irf):
    r = np.hypot(irf[:, 0], irf[:, 1]); ang = np.arctan2(irf[:, 1], irf[:, 0]); inner = []
    for t in np.linspace(-np.pi, np.pi, 144, endpoint=False):
        mm = np.abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 144
        if mm.sum() > 10: inner.append(irf[mm][np.argmin(r[mm])])
    inner = np.array(inner); M = np.c_[2 * inner[:, :2], np.ones(len(inner))]; q = np.linalg.lstsq(M, (inner[:, :2] ** 2).sum(1), rcond=None)[0]
    return q[:2], float(np.sqrt(q[2] + q[:2] @ q[:2]))
(cx, cy), rp = pupil(D[L == 4])
mid = np.r_[D[L == 4], D[L == 5]]; rr = np.hypot(mid[:, 0] - cx, mid[:, 1] - cy); ring = (rr >= 5.0) & (rr <= 5.9)
k, *_ = np.linalg.lstsq(np.c_[np.ones(ring.sum()), mid[ring, 0], mid[ring, 1]], mid[ring, 2], rcond=None)
tilt = (np.degrees(np.arctan(k[1])), np.degrees(np.arctan(k[2])))
# level: ROTATE (shape-preserving) so the root-ring plane normal (-kx, -ky, 1) becomes the depth axis
nrm = np.array([-k[1], -k[2], 1.0]); nrm /= np.linalg.norm(nrm); ez = np.array([0, 0, 1.0]); v = np.cross(nrm, ez); sn = np.linalg.norm(v); cs = nrm @ ez
Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); Rot = np.eye(3) + Vx + Vx @ Vx * ((1 - cs) / max(sn * sn, 1e-12))
ctr = np.array([cx, cy, float(np.median(mid[ring, 2]))]); D = (D - ctr) @ Rot.T + ctr
def sag(r, R, Q): return (R - np.sqrt(np.maximum(R * R - (1 + Q) * r * r, 1e-9))) / (1 + Q)
F = D[L == 3]; sel = np.hypot(F[:, 0], F[:, 1]) < 4.5
fr = least_squares(lambda p: p[4] + sag(np.hypot(F[sel, 0] - p[2], F[sel, 1] - p[3]), p[0], p[1]) - F[sel, 2], [7.8, -0.2, 0, 0, 0], loss="soft_l1", f_scale=0.01)
Rf, Qf, x0, y0, z0 = fr.x; D[:, 0] -= x0; D[:, 1] -= y0; D[:, 2] -= z0; cx -= x0; cy -= y0   # exact apex frame
F = D[L == 3]; Bk = D[L == 2]; selb = np.hypot(Bk[:, 0], Bk[:, 1]) < 4.0
frq = least_squares(lambda p: p[1] + sag(np.hypot(F[sel, 0], F[sel, 1]), p[0], -0.23) - F[sel, 2], [7.8, 0.0]); Rf_q023 = float(frq.x[0])   # Q is weakly determined: R at the population Q too
br = least_squares(lambda p: p[2] + sag(np.hypot(Bk[selb, 0], Bk[selb, 1]), p[0], p[1]) - Bk[selb, 2], [6.4, -0.3, 0.55], loss="soft_l1", f_scale=0.01)
Rb, Qb, cct = br.x
resF = np.sqrt(np.mean((sag(np.hypot(F[sel, 0], F[sel, 1]), Rf, Qf) - F[sel, 2]) ** 2)); resB = np.sqrt(np.mean((cct + sag(np.hypot(Bk[selb, 0], Bk[selb, 1]), Rb, Qb) - Bk[selb, 2]) ** 2))
# limbus: innermost sclera point per 5 deg, circle fit
S = D[L == 6]; rs = np.hypot(S[:, 0], S[:, 1]); angs = np.arctan2(S[:, 1], S[:, 0]); edge = []
for t in np.linspace(-np.pi, np.pi, 72, endpoint=False):
    m = np.abs(np.angle(np.exp(1j * (angs - t)))) < np.pi / 72
    if m.sum() > 10: edge.append(S[m][np.argmin(rs[m])][:2])
edge = np.array(edge); M = np.c_[2 * edge, np.ones(len(edge))]; q = np.linalg.lstsq(M, (edge ** 2).sum(1), rcond=None)[0]; limb = float(np.sqrt(q[2] + q[:2] @ q[:2])); limbC = q[:2]
# cornea meshes
NA, NR, RMAX = 360, 131, 6.5; rg = np.linspace(0, RMAX, NR); th = np.arange(NA) / NA * 2 * np.pi
def polar_grid(P, model, rcap):
    r = np.hypot(P[:, 0], P[:, 1]); t = np.mod(np.arctan2(P[:, 1], P[:, 0]), 2 * np.pi)
    ia = np.minimum((t / (2 * np.pi) * NA).astype(int), NA - 1); ir = np.minimum(np.round(r / (RMAX / (NR - 1))).astype(int), NR - 1)
    G = np.full((NA, NR), np.nan); key = ia * NR + ir; o = np.argsort(key); key, z = key[o], P[o, 2]
    u, st, cnt = np.unique(key, return_index=True, return_counts=True)
    for kk, s0, c in zip(u, st, cnt): G.flat[kk] = np.median(z[s0:s0 + c])
    cov = np.isfinite(G).mean()
    out = np.empty((NA, NR)); lastr = np.zeros(NA)
    for i in range(NA):
        row = G[i]; ok = np.isfinite(row) & (rg <= rcap)
        if ok.sum() < 5: out[i] = model(rg); lastr[i] = 0; continue
        idx = np.where(ok)[0]; last = idx.max(); v = np.interp(np.arange(NR), idx, row[idx]); res = v[last] - model(rg[last])
        v[last + 1:] = model(rg[last + 1:]) + res * np.exp(-(rg[last + 1:] - rg[last]) / 0.5); v[0] = 0 if model is front_m else v[0]
        out[i] = v; lastr[i] = rg[last]
    out = median_filter(out, size=3, mode=("wrap", "nearest")); return out, cov, lastr
front_m = lambda r: sag(r, Rf, Qf); back_m = lambda r: cct + sag(r, Rb, Qb)
# SMOOTH real surfaces (a cornea is optically smooth; raw OCT bins carry ~0.03 mm noise that ripples the refraction):
# conic + a 2D polynomial (degree 6: astigmatism, coma, trefoil ... the eye's own shape) fitted to the residual inside the
# data; beyond the data reach the polynomial residual fades over 0.5 mm onto the conic.
def poly_terms(x, y, deg=6, s=6.0):
    x, y = x / s, y / s; return np.stack([x ** i * y ** (n - i) for n in range(deg + 1) for i in range(n + 1)], -1)
def smooth_surface(P, model, rcap):
    r = np.hypot(P[:, 0], P[:, 1]); m = r < rcap; res = P[m, 2] - model(r[m]); A = poly_terms(P[m, 0], P[m, 1])
    c, *_ = np.linalg.lstsq(A, res, rcond=None); rms = float(np.sqrt(np.mean((A @ c - res) ** 2)))
    t = np.mod(np.arctan2(P[:, 1], P[:, 0]), 2 * np.pi); ia = np.minimum((t / (2 * np.pi) * NA).astype(int), NA - 1)
    reach = np.array([r[(ia == i) & m].max() if ((ia == i) & m).any() else 0 for i in range(NA)]); reach = np.maximum(reach, np.percentile(reach, 10))
    X = rg[None] * np.cos(th)[:, None]; Y = rg[None] * np.sin(th)[:, None]; poly = (poly_terms(X.ravel(), Y.ravel()) @ c).reshape(NA, NR)
    fade = np.exp(-np.maximum(0, rg[None] - reach[:, None]) / 0.5); G = model(rg)[None] + poly * fade
    # beyond the reach use the polynomial value AT the reach (not the extrapolated polynomial), fading
    for i in range(NA):
        j = np.searchsorted(rg, reach[i]); 
        if j < NR: G[i, j:] = model(rg[j:]) + poly[i, max(j - 1, 0)] * fade[i, j:]
    return G, rms, reach
GF, rmsF, lastF = smooth_surface(F, front_m, 5.8); GF -= GF[:, 0:1].mean() * 0; covF = float((lastF > 5.0).mean())
GB, rmsB, lastB = smooth_surface(Bk, back_m, 5.3); covB = float((lastB > 4.5).mean())
# back beyond its data: front + normal pachymetry from the edge thickness to 0.70 at the limbus
slope = np.gradient(GF, rg, axis=1); sec = np.sqrt(1 + slope ** 2)
for i in range(NA):
    e = max(lastB[i], 2.5); j = np.searchsorted(rg, e); t0 = (GB[i, j - 1] - GF[i, j - 1]) / sec[i, j - 1]
    for jj in range(j, NR): tN = t0 + (0.70 - t0) * np.clip((rg[jj] - e) / max(0.3, limb - e), 0, 1); GB[i, jj] = GF[i, jj] + tN * sec[i, jj]
GB = np.maximum(GB, GF + 0.3)
def write_obj(path, groups):
    with open(path, "w") as fh:
        vo = 1
        for name, G in groups:
            fh.write(f"g {name}\n")
            for i in range(NA):
                for j in range(NR): fh.write(f"v {rg[j] * np.cos(th[i]):.5f} {rg[j] * np.sin(th[i]):.5f} {G[i, j]:.5f}\n")
            for i in range(NA):
                for j in range(NR - 1):
                    a0 = vo + i * NR + j; a1 = vo + ((i + 1) % NA) * NR + j; fh.write(f"f {a0} {a0 + 1} {a1 + 1}\nf {a0} {a1 + 1} {a1}\n")
            vo += NA * NR
write_obj(os.path.join(od, "cornea.obj"), [("cornea_front", GF), ("cornea_back", GB)])
# iris raw IRM (pupil-centred polar grid in the levelled apex frame)
NAi, NSi, RROOT = 540, 64, 6.0
def igrid(P):
    dx, dy = P[:, 0] - cx, P[:, 1] - cy; t = np.mod(np.arctan2(dy, dx), 2 * np.pi); rho = np.hypot(dx, dy); s = (rho - rp) / (RROOT - rp); m = (s >= 0) & (s < 1)
    ia = np.minimum((t[m] / (2 * np.pi) * NAi).astype(int), NAi - 1); js = np.minimum((s[m] * NSi).astype(int), NSi - 1); key = ia * NSi + js; d = P[m, 2]
    o = np.argsort(key); key, d = key[o], d[o]; G = np.full(NAi * NSi, np.nan); u, st, cnt = np.unique(key, return_index=True, return_counts=True)
    for kk, s0, c in zip(u, st, cnt): G[kk] = np.median(d[s0:s0 + c])
    G = G.reshape(NAi, NSi); cov = np.isfinite(G).mean()
    for i in range(NAi):
        row = G[i]; ok = np.isfinite(row)
        if ok.sum() >= 2: idx = np.where(ok)[0]; row[~ok] = np.interp(np.where(~ok)[0], idx, row[idx])
    for j in range(NSi):
        col = G[:, j]; ok = np.isfinite(col)
        if ok.sum() >= 2: idx = np.where(ok)[0]; col[~ok] = np.interp(np.where(~ok)[0], np.r_[idx - NAi, idx, idx + NAi], np.r_[col[idx], col[idx], col[idx]])
        else: col[:] = np.nanmean(G)
    return median_filter(G, size=3, mode=("wrap", "nearest")), cov
IF, covIF = igrid(D[L == 4]); IB, covIB = igrid(D[L == 5]); IB = np.maximum(IB, IF + 0.05)
with open(irm_out, "wb") as fh:
    fh.write(b"IRM1"); fh.write(struct.pack("<4i", NAi, NSi, 0, 0)); fh.write(struct.pack("<3f", RROOT, rp, rp))
    fh.write(IF.astype("<f4").tobytes()); fh.write(IB.astype("<f4").tobytes()); fh.write(np.zeros(2, "<f4").tobytes())
# numbers
sc_ = (np.arange(NSi) + 0.5) / NSi; rho = rp + sc_ * (RROOT - rp); Fm, Bm = IF.mean(0), IB.mean(0); thk = Bm - Fm
at = lambda x, y, r: float(np.interp(r, x, y)); vis = rho <= limb
backr = lambda r: float(np.interp(r, rg, GB.mean(0))); frontr = lambda r: float(np.interp(r, rg, GF.mean(0)))
pmF = Fm[0]; rootF = at(rho, Fm, min(limb, 5.85)); chord = pmF + (rootF - pmF) * (rho - rho[0]) / (min(limb, 5.85) - rho[0]); bow = float(np.max((chord - Fm)[vis]))
N = dict(scan=os.path.basename(src), pupil_r=rp, pupil_centre=[float(cx), float(cy)], root_tilt_deg=[float(tilt[0]), float(tilt[1])], limbus_r=limb, limbus_centre=[float(limbC[0]), float(limbC[1])],
         cornea_front=dict(R=float(Rf), Q=float(Qf), rms=float(resF), R_at_Q_minus023=Rf_q023), cornea_back=dict(R=float(Rb), Q=float(Qb), rms=float(resB)), cct=float(cct),
         cornea_coverage_front=float(covF), cornea_coverage_back=float(covB), cornea_poly_resid_rms=[rmsF, rmsB], cornea_data_reach_front_p10=float(np.percentile(lastF, 10)), cornea_data_reach_back_p10=float(np.percentile(lastB, 10)),
         acd_pupil_plane=float(pmF - cct), acd_r4=at(rho, Fm, 4.0) - backr(4.0), acd_r5=at(rho, Fm, 5.0) - backr(5.0),
         iris_thk_root075=at(rho, thk, min(limb, 6.0) - 0.75), iris_thk_root2=at(rho, thk, min(limb, 6.0) - 2.0), iris_thk_max=float(thk[vis].max()), iris_bowing=bow,
         iris_coverage=[float(covIF), float(covIB)], front_depth_at_limbus=frontr(limb), back_depth_at_limbus=backr(limb))
json.dump(N, open(os.path.join(od, "numbers.json"), "w"), indent=1); print(json.dumps(N))
