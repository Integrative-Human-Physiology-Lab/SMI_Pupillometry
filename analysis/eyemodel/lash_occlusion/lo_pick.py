"""pick crossing examples for a crop sheet: python lo_pick.py T out_spec.json seed  sub:eye:cat:n ..."""
import sys, json, numpy as np
T, outp, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); X = np.load("D:/Komisaruk_Lab/Iris Study/LASH_OCCLUSION/crossings_%s.npy" % T, allow_pickle=True).item()
rng = np.random.default_rng(seed); spec = []
for a in sys.argv[4:]:
    sub, eye, cat, n = a.split(":"); n = int(n)
    keys = [k for k in X if k.startswith(sub + "|" + eye + "|")]; cand = []
    for k in keys:
        M = np.logical_and.reduce([X[k][q] for q in cat.split("+")])   # e.g. all+nearlid
        for i in np.where(M.any(1))[0]: cand.append((k, int(i), int(rng.choice(np.where(M[i])[0]))))
    for j in rng.choice(len(cand), min(n, len(cand)), replace=False):
        k, i, kk = cand[j]; c = k.split("|")[2]
        spec.append(dict(sub=sub, eye=eye, cond=c, i=i, k=kk, crossed=[int(q) for q in np.where(X[k]['any'][i])[0]], title="%s %s %s f%d %d deg [%s]" % (sub[:2] + sub[3:5], eye[0], c, i, kk, cat)))
json.dump(spec, open(outp, "w")); print(len(spec))
