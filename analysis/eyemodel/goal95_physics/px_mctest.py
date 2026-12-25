"""STEP 4b, the MOTION test over the hour (is a dark patch a lash shadow, from which light?). In the eye-registered maps S_k = W_k / A of every
usable sample k, a patch (64 px) around f531 position p is followed under each hypothesis (px_motion: shadow of a caster s mm away toward a
light, a lash seen directly s mm in front, eye-fixed), with that sample's OWN lid pose and eye pose. The template = mean of -log S along the
predicted path over TRAIN blocks; score = fraction of the HELD-OUT samples' patch variance it explains (R2; high-passed 25 px). Every
hypothesis has the same one-parameter search s in 0..10 mm chosen on TRAIN. s = 0 is 'rigid with the lid at the surface' for all of them.
NULL: lid poses permuted among the samples (the template sees the same images, wrong motion)."""
from px_common import *
import px_smap as SM, px_motion as MO
def load(reg):
    z = dict(np.load(DAT + f"smap_{reg}.npz")); shp = z["x"].shape; z["W"] = np.memmap(DAT + f"_W_{reg}.dat", np.float32, "r", shape=(len(z["use"]),) + shp); return z
def track(px, s, hyp, pose, eyeP, L=None):
    """patch pixels px (n, 2) at the f531 pose -> their eye-registered f531 px in a sample with lid pose `pose` (a, b, c) and eye pose eyeP"""
    d0 = rays(px[:, 0], px[:, 1]); P, n, _ = eye_hit(d0, P531); ps = Pose(*eyeP)
    if hyp == "eye": return px
    if hyp == "direct": X = P - d0 * s
    else: L = MO.LIGHTS[hyp] if L is None else L; X = np.where(((L - P) * n).sum(-1, keepdims=True) > 0, P + unit(L - P) * s, np.nan)
    Y = MO.lid_move(X, pose, P531.T) - P531.T + ps.T; o = CAM.pos if hyp == "direct" else L; P2, _, _ = eye_hit(unit(Y - o), ps, o=o); return proj(((P2 - ps.T) @ ps.R) @ P531.R.T + P531.T)
def hp(v, sh, sg):
    v = v.reshape(sh); m = np.isfinite(v).astype(np.float32); f = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), sg); return np.where(m > 0, v - f(np.nan_to_num(v)) / np.maximum(f(m), 1e-3), np.nan).ravel()
def scores(z, c, hyp, S_LIST, idx, poses, eyes, half=32, st=4, L=None):
    """-> per s: (train R2, held-out R2, n)"""
    x0, y0 = z["x"][0, 0], z["y"][0, 0]; X, Y = np.meshgrid(np.arange(c[0] - half, c[0] + half + 1, st, float), np.arange(c[1] - half, c[1] + half + 1, st, float)); px = np.stack([X.ravel(), Y.ravel()], 1); out = []
    for s in S_LIST:
        V = np.full((len(idx), len(px)), np.nan, np.float32)
        for j, k in enumerate(idx):
            q = track(px, s, hyp, poses[j], eyes[j], L); u = ((q[:, 0] - x0) / SM.ST).astype(np.float32); v = ((q[:, 1] - y0) / SM.ST).astype(np.float32); w = z["LS"][j]; V[j] = cv2.remap(w, u[None], v[None], cv2.INTER_LINEAR, borderValue=np.nan)[0]
        good = np.isfinite(V).mean(1) > 0.85; V[~good] = np.nan; V = V - np.nanmean(V, 1, keepdims=True); tr = z["train"][idx]; T = np.nanmean(V[tr & good], 0) if (tr & good).sum() > 10 else np.full(len(px), np.nan)
        r = [1 - np.nansum((V[k] - T) ** 2) / np.nansum(np.where(np.isfinite(T), V[k], np.nan) ** 2) if k.sum() > 10 else np.nan for k in (tr & good, ~tr & good)]; out.append((*r, int((~tr & good).sum()), T))
    return out
def prep(z, idx, sg=12):
    """-log S high-passed at sg grid px (24 px) for the chosen samples"""
    L = []
    for k in idx:
        s = -np.log(np.clip(z["W"][k] / z["gain"][k] / z["A"], 0.05, 5)); L.append(hp(cv2.GaussianBlur(np.nan_to_num(s), (0, 0), 0.8) * 1.0 + 0 * s, s.shape, sg).reshape(s.shape).astype(np.float32))
    z["LS"] = L
def sample_idx(z, n=500, seed=0):
    ok = np.isfinite(z["gain"]); rng = np.random.default_rng(seed); a = z["a"]; out = []
    for tr in (True, False):                                 # even in lid opening, so that motion is sampled
        k = np.where(ok & (z["train"] == tr))[0]; b = np.floor(a[k]); 
        for v in np.unique(b): q = k[b == v]; out += list(rng.choice(q, min(len(q), max(4, n // 2 // len(np.unique(b)))), replace=False))
    return np.sort(np.array(out))
def main(reg="nasal"):
    z = load(reg); idx = sample_idx(z); prep(z, idx); Q = np.load(DAT + "hour_pose.npz")["P"]; pose = np.load(DAT + "lidtrack.npz")["pose"]; u = z["use"][idx]; P_, E_ = pose[u], Q[u]; print("samples", len(idx), "train", z["train"][idx].sum(), "a range", np.percentile(P_[:, 0], [0, 50, 100]).round(1))
    c5 = np.load(DAT + "contact531.npz"); xs = range(950, 1240, 32) if reg == "nasal" else range(40, 200, 32); S_LIST = (0.01, 1, 2, 3, 4, 5, 6, 7, 8, 10); H_ = ["eye", "direct", "Nnear", "Nfar", "wrong_nasal_up", "wrong_nasal_down", "wrong_centre"] if reg == "nasal" else ["eye", "direct", "T", "wrong_centre"]; rng = np.random.default_rng(1); res = []
    for x in xs:
        for dy in (50, 85, 120):
            c = (x, float(np.interp(x, c5["x"], c5["y"])) + dy); row = dict(c=[c[0], round(c[1])], dy=dy)
            for h in H_ + ["PERM_Nnear"]:
                P2 = P_[rng.permutation(len(P_))] if h.startswith("PERM") else P_; r = scores(z, c, h.replace("PERM_", ""), S_LIST if h != "eye" else (0,), idx, P2, E_); t = np.array([q[0] for q in r]); 
                if not np.isfinite(t).any(): row[h] = None; continue
                j = int(np.nanargmax(t)); row[h] = dict(held=round(float(r[j][1]), 3), s=float(S_LIST[j]) if h != "eye" else 0, n=r[j][2], rigid=round(float(r[0][1]), 3))
            res.append(row); print(row["c"], dy, " | ".join(f"{h} " + (f"{row[h]['held']:.2f}@{row[h]['s']:.0f}" if row[h] else "-") for h in H_ + ["PERM_Nnear"]), flush=True)
    import json; json.dump(res, open(OUT + f"step4_motion_{reg}.json", "w"), indent=1)
if __name__ == "__main__": main(*(sys.argv[1:] or ["nasal"]))
