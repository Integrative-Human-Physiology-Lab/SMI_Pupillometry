"""STEP 2: semi-automatic 2D track of single lashes through consecutive frames of the C2 window (CPU).
Seed: a ridge centre line picked on one frame (lt_ridge.curves on the seed frame; ids chosen by eye on _scratch/cands_<g>.png).
Per next frame (forward and backward, every decoded frame, sequential): ridge map R (Hessian dark-line, sigma 2 px);
  1. rigid 2D move of the previous polyline (dx, dy, rotation about its centroid) maximising mean R along it: coarse grid
     (+-24 px step 3, +-6 deg step 2) then fine (+-3 px step 1, +-1.5 deg step 0.5);
  2. per-point snap along the normal (+-3 px) to the R maximum, then a cubic in arc length through the snapped points (the lash is
     a smooth rod: no kinks); the length is kept;
  3. quality = mean R along the result / mean R at the seed; the track stops in that direction when quality < 0.45 for 2 frames
     (blink, occlusion, motion blur) - frames are never bridged.
Output: LASH_TRIANG/step2/tracks.json {lash: {frame: polyline (picture px), quality}} + REVIEW/S2_track_<lash>.png (raw crops).
usage: lt_track.py seed_frame g_lo g_hi id[,id...]"""
import sys, os, json, numpy as np, cv2
import lt_common as C, lt_ridge as LR
OUTD = C.OUT + "step2/"; os.makedirs(OUTD, exist_ok=True)

def rot(Q, c, deg):
    a = np.radians(deg); M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); return (Q - c) @ M.T + c

def smooth_cubic(Q, deg=3):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = s / max(s[-1], 1e-6)
    V = np.vander(t, deg + 1); return np.stack([V @ np.linalg.lstsq(V, Q[:, k], rcond=None)[0] for k in range(2)], 1)

def step(R, Q):
    c = Q.mean(0); best = (-1, Q)
    for rng_xy, st_xy, rng_a, st_a, base in ((24, 3, 6, 2, None), (3, 1, 1.5, 0.5, "b")):
        Q0 = best[1] if base else Q; c = Q0.mean(0)
        for a in np.arange(-rng_a, rng_a + 1e-6, st_a):
            Qa = rot(Q0, c, a)
            for dx in np.arange(-rng_xy, rng_xy + 1e-6, st_xy):
                for dy in np.arange(-rng_xy, rng_xy + 1e-6, st_xy):
                    v = LR.sample(R, Qa + [dx, dy]).mean()
                    if v > best[0]: best = (v, Qa + [dx, dy])
    Q1 = best[1]; tg = np.gradient(Q1, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    ds = np.arange(-3, 3.01, 0.5); prof = np.stack([LR.sample(R, Q1 + d * nr) for d in ds], 1); Q2 = Q1 + ds[np.argmax(prof, 1)][:, None] * nr
    Q3 = smooth_cubic(Q2); return Q3, float(LR.sample(R, Q3).mean())

def track(seed_g, Q0, g_lo, g_hi):
    R, _ = LR.ridge(C.frame(seed_g)); q0 = float(LR.sample(R, Q0).mean()); out = {seed_g: (Q0, 1.0)}
    for direction in (+1, -1):
        Q = Q0.copy(); bad = 0; g = seed_g + direction
        while g_lo <= g <= g_hi:
            R, _ = LR.ridge(C.frame(g)); Qn, v = step(R, Q); qual = v / q0
            if qual < 0.45:
                bad += 1
                if bad >= 2: break
            else: bad = 0; Q = Qn; out[g] = (Q, qual)
            g += direction
    return out

if __name__ == "__main__":
    seed_g, g_lo, g_hi = map(int, sys.argv[1:4]); ids = [int(x) for x in sys.argv[4].split(",")]
    cands = {c["id"]: np.array(c["pts"], float) for c in json.load(open(C.OUT + f"_scratch/cands_{seed_g}.json"))}
    fn = OUTD + "tracks.json"; T = json.load(open(fn)) if os.path.exists(fn) else {}
    for i in ids:
        Q0 = LR.resample(cands[i], 3.0); tr = track(seed_g, Q0, g_lo, g_hi); name = f"g{seed_g}_c{i}"
        T[name] = dict(seed_frame=seed_g, seed_cand=i, frames={str(g): dict(poly=np.round(Q, 2).tolist(), quality=round(q, 3)) for g, (Q, q) in sorted(tr.items())})
        fr = sorted(tr); print(name, "tracked", len(fr), "frames", fr[0], "-", fr[-1], flush=True)
        json.dump(T, open(fn, "w"))
    C.log_inputs(OUTD + "inputs_md5_track.json")
