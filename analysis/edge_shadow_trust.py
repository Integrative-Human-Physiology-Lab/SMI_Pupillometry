"""PUPIL EDGE GOAL, step A (Valentin 2026-12-29: "use shadow model to correct for or set trust values in the pupil edge"). Does the shadow SEEN by the shadow-aware lash finder
(trained on artificial lashes with shadows, never on these eyes) improve (1) the trust value of each edge point, (2) the edge itself? Edge = the GUI's shadow-proof edge. Truth, moments, people as in edge_reliability.py.
Control: the same shadow map read at a wrong place (30 degrees further round the pupil). Touches no GUI file and no saved model.   usage: points | maps | test"""
import os, sys, json, numpy as np; os.environ["BOUNDARY"] = "shadow-proof"; ME = os.path.abspath(__file__); HERE = os.path.dirname(ME); sys.path.insert(0, HERE); O = "D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/shadow_goal/"; KS = (-14, -7, 0, 7, 14, 24)
src = open(os.path.join(HERE, "edge_reliability.py"), encoding="utf8").read(); a_ = "X=features(im, a, le)[s], e=err[s]"; assert src.count(a_) == 1; src = src.replace(a_, "P=p[s], c=cc, " + a_).split('if __name__ == "__main__":')[0]; __file__ = os.path.join(HERE, "edge_reliability.py"); exec(src); __file__ = ME
def dat():
    sys.path.insert(0, PH); cwd = os.getcwd(); os.chdir(PH); from px_common import DAT; d = os.path.abspath(DAT) + "/"; os.chdir(cwd); return d
if __name__ == "__main__":
    from collections import Counter
    if sys.argv[1] == "points":
        from multiprocessing import Pool; d = dat(); J = jobs(d)
        with Pool(12, _init, (d,)) as p: D = p.map(moment, J, chunksize=4)
        print(Counter(x if isinstance(x, str) else "used" for x in D)); D = [x for x in D if not isinstance(x, str)]; np.save(O + "points.npy", np.array(D, object), allow_pickle=True); print("moments", len(D))
    elif sys.argv[1] == "maps":
        sys.path.insert(0, os.path.join(HERE, "eyemodel", "montecarlo_v2")); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet"); import mc2_gpu; mc2_gpu.acquire("edge shadow maps"); import torch, clipnet as c
        W = "D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/kaggle_clip_out/clip_t1.pt"; n = c.ClipNet().cuda(); n.load_state_dict(torch.load(W, map_location="cuda", weights_only=True)); n.eval(); D = list(np.load(O + "points.npy", allow_pickle=True)); d = dat(); C = {}
        with torch.no_grad():
            for j, m in enumerate(D):
                t = m["tag"]
                if t not in C: C[t] = np.load(d + ("cover_BNL.npy" if t == "BNL" else f"local_cache_{t}.npy"), mmap_mode="r")
                im = np.asarray(C[t][m["f"]]); J = cv2.resize(im, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA); J = J[:J.shape[0] // 8 * 8, :J.shape[1] // 8 * 8]
                with torch.autocast("cuda", torch.float16): p = n(c.norm(torch.from_numpy(J.copy()).cuda().float()[None, None] / 255).expand(-1, 7, -1, -1))[0]
                p = p.float(); mp = [p[12].cpu().numpy(), p[:12].amax(0).cpu().numpy()]; q = m["P"] - m["c"]; F = []
                for rot in (0., np.radians(30), np.radians(-30)):
                    R = np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]]); v = q @ R; u = v / np.hypot(*v.T)[:, None]; g = [[_at(M, (m["c"][0] + v[:, 0] + k * u[:, 0] + .5) * .6 - .5, (m["c"][1] + v[:, 1] + k * u[:, 1] + .5) * .6 - .5) for k in KS] for M in mp]; F.append(np.clip(np.array(g).reshape(2 * len(KS), -1).T, -12, 6))
                m["S"] = np.array(F, np.float32)
                if j == 0: print("picture", im.shape, "map", mp[0].shape, flush=True)
        mc2_gpu.release(); np.save(O + "points_maps.npy", np.array(D, object), allow_pickle=True); print("maps done", len(D))
    else:
        D = list(np.load(O + "points_maps.npy", allow_pickle=True)); P = np.array([m["tag"][:2] for m in D]); near = [m["gap"] < 70 for m in D]; mu = np.concatenate([m["S"][0] for m in D]).mean(0); sd = np.concatenate([m["S"][0] for m in D]).std(0) + 1e-3; pe = np.unique(P)
        def ex(m, k): z = (m["S"][k] - mu) / sd; return np.c_[z, z[:, :6] ** 2, z[:, :6] * np.exp(-np.maximum(m["gap"], 0) / 25)[:, None], z[:, 2:3] * (m["X"][:, 1:4] - [1, 1, 0])]
        def B(m, w): b = basis(m["X"]); return b if w == "today" else np.c_[b, ex(m, 0 if w == "with shadow map" else (1 if m["f"] % 2 else 2))]
        def solve(T, w, y, lam):
            G = h = 0; n = Counter(P[T])
            for i in T: k = 1. / len(D[i]["e"]) / n[P[i]]; b = B(D[i], w); G = G + k * b.T @ b; h = h + k * b.T @ y(D[i])
            return np.linalg.solve(G / len(n) + lam * np.eye(len(G)), h / len(n))
        def loo(w, y, lam=3e-3): 
            o = {}
            for q in pe:
                c = solve(np.flatnonzero(P != q), w, y, lam)
                for i in np.flatnonzero(P == q): o[i] = B(D[i], w) @ c
            return o
        cat = lambda f: np.concatenate([f(i)[near[i]] for i in range(len(D))]); who = np.concatenate([np.full(near[i].sum(), P[i]) for i in range(len(D))]); e = cat(lambda i: np.abs(D[i]["e"])); r = lambda x: np.argsort(np.argsort(x)); print(len(D), "moments, people", len(pe), "points near lid", len(e))
        base = None
        for w in ("today", "with shadow map", "shadow in wrong place"):
            S = loo(w, lambda m: np.clip(np.abs(m["e"]), 0, 12)); s = cat(lambda i: S[i]); a = np.array([[e[who == q].mean()] + [e[who == q][s[who == q] <= np.quantile(s[who == q], f)].mean() for f in (.8, .6, .4)] + [np.corrcoef(r(s[who == q]), r(e[who == q]))[0, 1]] for q in pe]); base = a if base is None else base
            print("TRUST  %-22s all %.2f | trusted 80 %% %.2f, 60 %% %.2f, 40 %% %.2f px | rank corr %.2f | better than today in %d of %d people (60 %%)" % (w, *a.mean(0), (a[:, 2] < base[:, 2]).sum(), len(pe)))
        for w in ("today", "with shadow map", "shadow in wrong place"):
            S = loo(w, lambda m: np.clip(m["e"], -8, 8), 1e-2); s = cat(lambda i: D[i]["e"] - S[i]); a = np.array([(e[who == q].mean(), np.abs(s[who == q]).mean(), np.median(e[who == q]), np.median(np.abs(s[who == q]))) for q in pe]); print("CORRECT, learnt from other people, %-22s mean %.2f -> %.2f, median %.2f -> %.2f px, better in %d of %d" % (w, *a.mean(0), (a[:, 1] < a[:, 0]).sum(), len(pe)))
        print("STEPADONE")
