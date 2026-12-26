"""Training sets for the gap test: 150 good frames per arm (same number in every arm), none closer than GAP frames to any scored frame; the nearest allowed frame on each side of each scored frame is always in. 4 folds cover the 10 training-side frames."""
import numpy as np, json
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; za = np.load(O + "frames_all.npz"); w = za["w"] / za["w"].max(); g = za["g"].astype(int)[w >= .1]; N = 150
for k, he in {"A": [62666, 62706, 62762], "B": [62874, 63002, 63050], "C": [63106, 63146, 63210], "D": [63370]}.items():
    ga = za["g"].astype(int); c = ga[(np.abs(ga[:, None] - he).min(1) > 150)]; cw = np.array([w[list(ga).index(x)] for x in c]); b = []      # base: 60 sharp, still frames, all > 150 frames away; the common start of all four arms
    for part in np.array_split(np.arange(len(c)), 60): b.append(int(c[part[cw[part].argmax()]]))
    json.dump(dict(fold=k, gap="base", tr=sorted(b), he=he), open(O + f"gapset_{k}_base.json", "w")); print(k, "base", len(set(b)), "median weight", round(float(np.median([w[list(ga).index(x)] for x in b])), 2))
    for G in (2, 16, 60, 150):
        ok = g[np.abs(g[:, None] - he).min(1) > G]; must = set()
        for h in he: must |= set(ok[ok < h][-1:].tolist()) | set(ok[ok > h][:1].tolist())
        rest = [x for x in ok.tolist() if x not in must]; tr = sorted(must | set(np.array(rest)[np.linspace(0, len(rest) - 1, N - len(must)).round().astype(int)].tolist())); assert len(tr) == N and min(abs(a - b) for a in tr for b in he) > G
        json.dump(dict(fold=k, gap=G, tr=tr, he=he, weighted=1), open(O + f"gapset_{k}_{G}.json", "w")); print(k, G, "allowed", len(ok), "nearest", [min(abs(t - h) for t in tr) for h in he])
