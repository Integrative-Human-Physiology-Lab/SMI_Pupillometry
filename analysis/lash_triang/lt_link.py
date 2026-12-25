"""Item 2: LINK a triangulated lash into another event / span by PREDICTION, then track it there (CPU).
1. predict: the 3D lash (marks from step3 json, fitted on its own span only) is projected with the target frame's lid pose; only
   the arc part that was OBSERVED in the source span is used (lt3b.observed_range);
2. snap: small rigid search of the predicted 2D piece (+-8 px, +-3 deg) then the +-3 px normal snap (lt_track.step machinery);
   link error = median distance snapped <-> predicted (a held-out prediction error in a NEW event: no data of it was used);
3. null: the same snap started from the prediction shifted +-14 px along its normal; the link is ACCEPTED only if the true start's
   ridge score beats both nulls and its snapped curve differs from theirs (they do not converge onto the same lash);
4. track: frame-to-frame from the linked frame through the target span (lt_track.track), forward and backward.
Writes step2/tracks.json entries '<lash>@<span>' and step2/links.json. usage: lt_link.py tri_json lash pose_dir g_link g_lo g_hi tag"""
import sys, os, json, numpy as np
import lt_common as C, lt_pose as P, lt_ridge as LR, lt_track as TK
import lt3b_triang as T3

def snap(R, Q, rng=8, ra=3):
    best = (-1, Q); c = Q.mean(0)
    for a in np.arange(-ra, ra + 1e-6, 1.0):
        Qa = TK.rot(Q, c, a)
        for dx in range(-rng, rng + 1):
            for dy in range(-rng, rng + 1):
                v = LR.sample(R, Qa + [dx, dy]).mean()
                if v > best[0]: best = (v, Qa + [dx, dy])
    Q1 = best[1]; tg = np.gradient(Q1, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    ds = np.arange(-3, 3.01, 0.5); prof = np.stack([LR.sample(R, Q1 + d * nr) for d in ds], 1); Q2 = TK.smooth_cubic(Q1 + ds[np.argmax(prof, 1)][:, None] * nr)
    return Q2, float(LR.sample(R, Q2).mean())

def link(marks, obs_rng, view, g):
    X = T3.lash(np.array(marks)); q, _ = C.project(X, view); f = np.linspace(0, 1, len(q))
    sel = (f >= obs_rng[0]) & (f <= obs_rng[1]); Qp = LR.resample(q[sel], 3.0); R, _ = LR.ridge(C.frame(g))
    tg = np.gradient(Qp, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    Qs, sc = snap(R, Qp); err = float(np.median(T3.pt_to_poly(Qs, Qp)))
    nulls = []
    for sh in (-14, 14):
        Qn, sn = snap(R, Qp + sh * nr); nulls.append(dict(shift=sh, score=round(sn, 3), dist_to_true_snap_px=round(float(np.median(T3.pt_to_poly(Qn, Qs))), 2)))
    ok = all(sc > n["score"] for n in nulls) and all(n["dist_to_true_snap_px"] > 4 for n in nulls)
    return dict(g=g, pred=Qp, snapped=Qs, score=sc, link_err_px=err, nulls=nulls, accepted=bool(ok))

if __name__ == "__main__":
    trij, lash, pdir, gl, g_lo, g_hi, tag = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    r = json.load(open(C.OUT + f"step3/{trij}"))[lash]; m = list(r["marks"].values()); obs = r["observed_range"]
    d = T3.load_pose(gl, [pdir]); L = link(m, obs, T3.view(d), gl)
    print(lash, "->", tag, "g", gl, "link err %.2f px score %.2f nulls %s accepted %s" % (L["link_err_px"], L["score"], L["nulls"], L["accepted"]), flush=True)
    fl = C.OUT + "step2/links.json"; LJ = json.load(open(fl)) if os.path.exists(fl) else {}
    LJ[f"{lash}@{tag}"] = dict(source=trij, g=gl, pose_dir=pdir, link_err_px=round(L["link_err_px"], 2), score=round(L["score"], 3), nulls=L["nulls"], accepted=L["accepted"],
                               pred=np.round(L["pred"], 2).tolist(), snapped=np.round(L["snapped"], 2).tolist())
    json.dump(LJ, open(fl, "w"), indent=1)
    if L["accepted"] and g_hi > g_lo:
        tr = TK.track(gl, L["snapped"], g_lo, g_hi); fn = C.OUT + "step2/tracks.json"; T = json.load(open(fn))
        T[f"{lash}@{tag}"] = dict(seed_frame=gl, linked_from=lash, frames={str(g): dict(poly=np.round(Q, 2).tolist(), quality=round(q, 3)) for g, (Q, q) in sorted(tr.items())})
        json.dump(T, open(fn, "w")); fr = sorted(tr); print("tracked", len(fr), fr[0], "-", fr[-1])
    elif L["accepted"]:
        fn = C.OUT + "step2/tracks.json"; T = json.load(open(fn))
        T[f"{lash}@{tag}"] = dict(seed_frame=gl, linked_from=lash, frames={str(gl): dict(poly=np.round(L["snapped"], 2).tolist(), quality=1.0)}); json.dump(T, open(fn, "w"))
    C.log_inputs(C.OUT + f"step2/inputs_md5_link_{tag}.json")
