"""Data for ILLUMINATION FROM SHADOWS (Sato, Sato & Ikeuchi 2003): darkening ratios r = light now / light of the same eye point when the lid is far
away, for many hour samples (each a mean of ~7 frames) spread over lid opening and time blocks.
  sclera (nasal + temporal)  W / A of px_smap (eye-fixed albedo x unshadowed light)
  iris                       lin(grey) / A_iris(rn, theta), A_iris = median over TRAIN samples whose contact line is >= 110 px above the point;
                             rn = position between pupil edge and limbus (the stroma moves with the pupil)
Receivers in goggle mm with the frame's own eye pose; lid pose (a, b, c = 0). -> data/ill_data.npz"""
from px_common import *
import px_layer as L, px_lidtrack as LT, px_smap as SM, px_mctest as MT
RN = np.linspace(0.15, 0.85, 8); TH = np.radians(np.arange(0, 360, 4.0))
def iris_frame(im, ps, y):
    k = np.isfinite(y); f = LT.pupil(im, ps)[0]
    if f is None: return None
    cc, r0 = f; t, p, ok = L.pupil_edge(im, cc, r0, 120, 36); ok &= p[:, 1] > np.interp(p[:, 0], LT.XS[k], y[k]) + 50
    if ok.sum() < 45: return None
    X = iris_hit(rays(p[ok, 0], p[ok, 1]), ps)[0]; q = np.stack([(X - ps.ic) @ ps.eu, (X - ps.ic) @ ps.ev], 1); q = q[np.isfinite(q).all(1)]; c2, rp = L.fit_circle(q)
    if not 1 < rp < 4.4: return None
    r = rp + RN[:, None] * (5.6 - rp); w = 1 - RN[:, None]; Xi = ps.ic + (c2[0] * w + r * np.cos(TH))[..., None] * ps.eu + (c2[1] * w + r * np.sin(TH))[..., None] * ps.ev; px = iris_to_px(Xi.reshape(-1, 3), ps).reshape(Xi.shape[:2] + (2,)); 
    th = cv2.dilate(((cv2.morphologyEx(u8(im), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)) > 22) | (im > 200)).astype(np.uint8), np.ones((9, 9), np.uint8)); g = cv2.GaussianBlur(im, (0, 0), 1.5); s = lambda A, m: cv2.remap(A, px[..., 0].astype(np.float32), px[..., 1].astype(np.float32), m, borderValue=np.nan)
    v = SM.lin(s(g, cv2.INTER_LINEAR)); v[s(th, cv2.INTER_NEAREST) > 0] = np.nan; d = px[..., 1] - np.interp(px[..., 0], LT.XS[k], y[k]); v[d < 6] = np.nan; return Xi, v, d
def main(n=72):
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz")["P"]; zN, zT = MT.load("nasal"), MT.load("temporal"); u = zN["use"]; assert (u == zT["use"]).all(); P0 = np.load(DAT + "pose_c0.npz")["P"]; a = P0[:, 0]; blk = m["block"][u]; ok = np.isfinite(zN["gain"]) & np.isfinite(zT["gain"]) & (np.abs(P0[:, 1]) < 5); rng = np.random.default_rng(0)
    y_of = lambda j: LT.curve(P0[j], Pose(*Q[u[j]])); AI, hi = [], np.where(ok & zN["train"] & (a > 1))[0]; hi = rng.permutation(hi)[:260]
    for j in hi:
        f = iris_frame(grey(mm, u[j]), Pose(*Q[u[j]]), y_of(j))
        if f is None: continue
        v = f[1].copy(); far = f[2] > 110; v /= np.nanmedian(np.where(f[2] > 220, v, np.nan)); v[~far] = np.nan; AI.append(v)
    AI = np.array(AI); A = np.where(np.isfinite(AI).sum(0) >= 12, np.nanmedian(AI, 0), np.nan); print("iris albedo from", len(AI), "samples, covered %.2f" % np.isfinite(A).mean()); pick = []
    for tr in (True, False):
        for lo in np.arange(-8, 13, 1.5): k = np.where(ok & (zN["train"] == tr) & (a >= lo) & (a < lo + 1.5))[0]; pick += list(rng.choice(k, min(len(k), int(np.ceil(n / 14))), replace=False))
    for z, reg in ((zN, "nasal"), (zT, "temporal")):           # sclera albedo x unshadowed light: TRAIN samples with the lid >= 130 px away
        Dm = np.memmap(DAT + f"_D_{reg}.dat", np.float32, "r", shape=z["W"].shape); T_ = np.where(zN["train"] & np.isfinite(z["gain"]))[0]; T_ = np.r_[rng.permutation(T_[a[T_] < 5])[:350], T_[a[T_] >= 5]]; W4 = np.stack([np.where(Dm[t][::4, ::4] > 130, nblur(z["W"][t])[::4, ::4] / z["gain"][t], np.nan) for t in T_]); c = np.isfinite(W4).sum(0); z["A4"] = np.where(c >= 25, np.nanmedian(W4, 0), np.nan); print(reg, "sclera albedo covered %.2f" % np.isfinite(z["A4"]).mean())
    out = dict(X=[], n=[], r=[], d=[], reg=[], fr=[], px=[]); meta = []
    for f, j in enumerate(pick):
        ps = Pose(*Q[u[j]]); y = y_of(j); k = np.isfinite(y)
        for ri, z in ((0, zN), (1, zT)):
            st = 4; x, yy = z["x"][::st, ::st], z["y"][::st, ::st]; P, nn, cor = eye_hit(rays(x, yy), P531); r = nblur(z["W"][j])[::st, ::st] / z["gain"][j] / z["A4"]; Pe = (P - P531.T) @ P531.R @ ps.R.T + ps.T; q = proj(Pe); d = q[..., 1] - np.interp(q[..., 0], LT.XS[k], y[k]); g = np.isfinite(r) & ~cor & (d > 8) & (d < 260) & (q[..., 0] > LT.XS[k][0]) & (q[..., 0] < LT.XS[k][-1]); out["X"].append(Pe[g]); out["n"].append(unit(Pe - ps.T)[g]); out["r"].append(r[g]); out["d"].append(d[g]); out["px"].append(q[g]); out["reg"].append(np.full(g.sum(), ri)); out["fr"].append(np.full(g.sum(), f))
        fi = iris_frame(grey(mm, u[j]), ps, y)
        if fi is not None:
            Xi, v, d = fi; v = v / np.nanmedian(np.where(d > 220, v / A, np.nan)) / A; g = np.isfinite(v) & (d < 260); out["X"].append(Xi[g]); out["n"].append(np.broadcast_to(ps.axis, Xi.shape)[g]); out["r"].append(v[g]); out["d"].append(d[g]); out["px"].append(np.full((g.sum(), 2), np.nan)); out["reg"].append(np.full(g.sum(), 2)); out["fr"].append(np.full(g.sum(), f))
        meta.append((u[j], *P0[j], *Q[u[j]], zN["train"][j], j))
    out = {k: np.concatenate(v) for k, v in out.items()}; np.savez_compressed(DAT + "ill_data.npz", meta=np.array(meta, float), A_iris=A, **out); print("samples", len(pick), "receivers", len(out["r"]), "per region (nasal, temporal, iris)", np.bincount(out["reg"].astype(int)))
    for ri, nm in enumerate(("nasal", "temporal", "iris")): 
        for tr in (1, 0): e = np.array(meta)[out["fr"], 8] == tr; print("  ", nm, "train" if tr else "held", [(int(lo), round(float(np.median(out["r"][(out["reg"] == ri) & e & (out["d"] >= lo) & (out["d"] < lo + 25)])), 3)) for lo in (8, 33, 58, 83, 120, 180) if ((out["reg"] == ri) & e & (out["d"] >= lo) & (out["d"] < lo + 25)).any()])
if __name__ == "__main__": main()
