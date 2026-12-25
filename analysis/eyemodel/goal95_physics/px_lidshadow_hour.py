"""STEP 2 over the hour: the lid's shadow on the iris through the cornea, on held-out time blocks. Per sample: iris reflectance profile
A(r') (r' = position between pupil edge and limbus) from this frame's own iris >= 170 px below the contact line, divided by the modelled light
there; prediction for the upper iris = A(r') x light with lid. Global numbers fitted on TRAIN blocks only: weights of nasal LED, temporal LED,
broad field (NNLS on the unshadowed + shadowed iris of the train frames). Rivals: no lid shadow; an EMPIRICAL band (train mean ratio against
px below the border, per third of the iris); the same physics WITHOUT refraction. Score: rms grey, 4..70 px below the contact line."""
from px_common import *
import px_layer as L, px_lidtrack as LT, px_smap as SM
from scipy.optimize import nnls
def frame_data(mm, i, Q, Z, step=5):
    ps = Pose(*Q["P"][i]); im = grey(mm, i); y = LT.curve(Z["pose"][i], ps); k = np.isfinite(y); f = LT.pupil(im, ps)[0]
    if f is None: return None
    (cc, r0) = f; t, p, ok = L.pupil_edge(im, cc, r0, 120, 36); yc = np.interp(p[:, 0], LT.XS[k], y[k]); ok &= p[:, 1] > yc + 60
    if ok.sum() < 50: return None
    X = iris_hit(rays(p[ok, 0], p[ok, 1]), ps)[0]; q = np.stack([(X - ps.ic) @ ps.eu, (X - ps.ic) @ ps.ev], 1); c2, rp = L.fit_circle(q[np.isfinite(q).all(1)])
    if not 1 < rp < 4.6: return None
    y0 = int(max(np.nanmin(y) - 5, 0)); out = {}
    for nm, n_ in (("phys", 1.3375), ("norefr", 1.0001)):
        import px_common as C; C.N_EYE = n_; L.N_EYE = n_
        R = L.layer(ps, LT.XS[k], y[k], pupil=None, step=step, x0=150, y0=y0, w=800, h=min(760, H - y0)); out[nm] = R
    C.N_EYE = 1.3375; L.N_EYE = 1.3375; R = out["phys"]; Xi = R["X"]; rr = np.hypot((Xi - ps.ic) @ ps.eu - c2[0], (Xi - ps.ic) @ ps.ev - c2[1]); rn = (rr - rp) / (5.6 - rp); g = cv2.GaussianBlur(im, (0, 0), 1.5)[R["y"].astype(int), R["x"].astype(int)]
    d = R["y"] - np.interp(R["x"][0], LT.XS[k], y[k])[None]; th = np.abs(cv2.morphologyEx(u8(im), cv2.MORPH_TOPHAT, np.ones((25, 25), np.uint8)))[R["y"].astype(int), R["x"].astype(int)]; m = (R["role"] == 2) & (rn > 0.1) & (rn < 0.86) & (g < 200) & (th < 25)
    return dict(m=m, d=d, rn=rn, g=g, x=R["x"], **{f"{a}_{q}": out[a][q] for a in out for q in ("EN", "ET", "EF", "VN", "VT", "VF")})
def light(F, w, tag, lid=True): return sum(w[j] * F[f"{tag}_E{q}"] * (F[f"{tag}_V{q}"] if lid else 1) for j, q in enumerate("NTF"))
def profile(F, light0):
    m = F["m"] & (F["d"] > 170); v = SM.lin(F["g"]) / np.maximum(light0, 1e-9); b = np.linspace(0.1, 0.86, 9); c = [np.median(v[m & (F["rn"] >= b[j]) & (F["rn"] < b[j + 1])]) if (m & (F["rn"] >= b[j]) & (F["rn"] < b[j + 1])).sum() > 12 else np.nan for j in range(8)]; c = np.array(c); k = np.isfinite(c)
    return None if k.sum() < 5 else np.interp(F["rn"], (0.5 * (b[1:] + b[:-1]))[k], c[k])
def enc(l): return 14 + 241 * np.clip(l, 1e-6, None) ** 0.45
def main(n=160):
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "lidtrack.npz"); ok = (Q["src"] >= 0) & (Q["res"] < 6) & (Z["en"] > SM.EN_MIN) & (Z["pose"][:, 0] > -6) & (np.abs(Q["P"][:, :2]) < 8).all(1); rng = np.random.default_rng(0); blk = m["block"]; pick = []
    for b in range(8):
        for lo, hi in ((-6, -1), (-1, 3), (3, 7), (7, 17)):
            k = np.where(ok & (blk == b) & (Z["pose"][:, 0] >= lo) & (Z["pose"][:, 0] < hi))[0]; pick += list(rng.choice(k, min(len(k), n // 32 + 1), replace=False))
    D = [(i, frame_data(mm, i, Q, Z)) for i in pick]; D = [(i, f) for i, f in D if f is not None]; tr = np.array([blk[i] % 2 == 0 for i, _ in D]); print("frames", len(D), "train", tr.sum())
    W_ = {}
    for tag in ("phys", "norefr"):
        w = np.array([1.0, 1.0, 1.0]) / np.array([np.median([np.median(f[f"{tag}_E{q}"][f["m"]]) for _, f in D]) for q in "NTF"])
        for it in range(8):
            A, y = [], []
            for (i, f), t in zip(D, tr):
                if not t: continue
                p = profile(f, light(f, w, tag))
                if p is None: continue
                k = f["m"] & (f["d"] > 4) & (f["d"] < 300); s = SM.lin(f["g"])[k]; A.append(np.stack([p[k] * f[f"{tag}_E{q}"][k] * f[f"{tag}_V{q}"][k] for q in "NTF"], 1) / s[:, None] ** 0.55); y.append(s ** 0.45)
            wn = nnls(np.concatenate(A), np.concatenate(y))[0]; w = 0.5 * w + 0.5 * wn * (w.sum() / max(wn.sum(), 1e-12))
        W_[tag] = w; e = [np.median([np.median(f[f"{tag}_E{q}"][f["m"]]) for _, f in D]) for q in "NTF"]; s = w * e; print(tag, "light shares on the iris N / T / field", (s / s.sum()).round(3))
    db = np.arange(0, 171, 6); emp = np.zeros((3, len(db))); cnt = emp.copy()                       # empirical band: ratio to the no-shadow model
    third = lambda f: np.clip(((f["x"] - 150) / 267).astype(int), 0, 2)
    pr = {}
    for (i, f), t in zip(D, tr):
        p0 = profile(f, light(f, W_["phys"], "phys", False)); pr[i] = p0
        if p0 is None or not t: continue
        r = SM.lin(f["g"]) / np.maximum(p0 * light(f, W_["phys"], "phys", False), 1e-9); 
        for a in range(3):
            for j in range(len(db)): k = f["m"] & (third(f) == a) & (np.abs(f["d"] - db[j]) < 3); emp[a, j] += r[k].sum(); cnt[a, j] += k.sum()
    emp /= np.maximum(cnt, 1); rows = []
    for (i, f), t in zip(D, tr):
        p = {a: profile(f, light(f, W_[a], a)) for a in W_}
        if pr[i] is None or any(v is None for v in p.values()): continue
        L0 = light(f, W_["phys"], "phys", False); pred = dict(none=enc(pr[i] * L0), empirical=enc(pr[i] * L0 * np.stack([np.interp(f["d"], db, emp[a]) for a in range(3)])[third(f), np.arange(f["d"].shape[0])[:, None], np.arange(f["d"].shape[1])[None]]), physics=enc(p["phys"] * light(f, W_["phys"], "phys")), norefr=enc(p["norefr"] * light(f, W_["norefr"], "norefr")))
        k = f["m"] & (f["d"] > 4) & (f["d"] < 70)
        if k.sum() > 60: rows.append([t, Z["pose"][i, 0]] + [np.sqrt(((v - f["g"])[k] ** 2).mean()) for v in pred.values()] + [np.mean((v - f["g"])[k]) for v in pred.values()])
    R = np.array(rows, float); names = list(pred); np.savez(DAT + "lidshadow_hour.npz", R=R, names=names, w=W_["phys"], w_norefr=W_["norefr"], emp=emp, db=db)
    for nm, k in (("TRAIN", R[:, 0] == 1), ("HELD-OUT", R[:, 0] == 0)): print(nm, k.sum(), {a: "rms %.1f bias %+.1f" % (np.median(R[k, 2 + j]), np.median(R[k, 6 + j])) for j, a in enumerate(names)})
    for lo, hi in ((-6, -1), (-1, 3), (3, 7), (7, 17)): k = (R[:, 0] == 0) & (R[:, 1] >= lo) & (R[:, 1] < hi); print("  held-out opening", lo, hi, k.sum(), {a: round(float(np.median(R[k, 2 + j])), 1) for j, a in enumerate(names)} if k.any() else "")
if __name__ == "__main__": main()
