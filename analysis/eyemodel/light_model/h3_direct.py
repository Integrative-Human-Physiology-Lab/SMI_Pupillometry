"""H3 'direct view' follow-up (repo .venv, CPU; fullrec READ-ONLY). Uses fair_lights_pred.pkl (oracle depth per held-out track).
(1) Leave-track-out depth: each held-out shadow track's depth delta (mm in front of the sclera on its steady ray) = the median ORACLE
    delta of the OTHER shadow tracks of the same reopening within 80 px (else all others). Transductive: it uses neighbouring
    held-out tracks' motion, never the track's own non-steady frames. Scored on the frozen point set.
(2) Where would such 'direct-view lash points' be in 3D? Height above eye level (y) and forward position (-z) of the oracle points
    in the eye frame, vs the lash3d strands (fullrec: 100 % above eye level, median 4.0 mm up, 18 mm forward).
Writes ../h3_direct.json."""
import sys, json, pickle, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import fair_lights as FL
FM, G = FL.FM, FL.G; OUT = FL.OUT; KEYS = FL.KEYS; BASE = FL.BASE
P = pickle.load(open(OUT + "fair_lights_pred.pkl", "rb")); INFO = P["info"]; PRED = P["pred"]
orc = {(k[1], k[2]): v for k, v in INFO.items() if k[0] == "direct_oracle"}
hk = {}
for k in KEYS: hk.setdefault(k[0], []).append(k)
E = {}; EBA = {}; pos = []
for rid, ks in hk.items():
    R = FM.Reo(rid); R.set(); tr = sorted({k[1] for k in ks}); s0 = R.s[R.il]
    for j in tr:
        oth = [i for i in tr if i != j and (rid, i) in orc]
        if not oth: continue
        near = [i for i in oth if np.linalg.norm(s0[i] - s0[j]) < 80]; dl = float(np.median([orc[(rid, i)] for i in (near or oth)]))
        p = FL.direct_track(R, j, np.array([dl]))[0]
        for (_, _, t) in [k for k in ks if k[1] == j]:
            if np.isfinite(p[t]).all(): E[(rid, j, t)] = float(np.linalg.norm(p[t] - R.s[t, j]))
        d = G.ray(s0[j, 0] - 235, s0[j, 1]); Pg, _ = G.globe_hit(s0[j, 0] - 235, s0[j, 1]); lg = float((Pg - G.C) @ d); X = G.C + d * (lg - orc[(rid, j)])
        pos.append((orc[(rid, j)], X[1], -X[2], np.linalg.norm(X)))
ks = [k for k in KEYS if k in E]; v = np.array([E[k] for k in ks]); mv = np.array([BASE[k][3] >= 15 for k in ks])
ba = {}
import json as _j
pos = np.array(pos); off = pos[:, 0] > 1.0
out = dict(leave_track_out=dict(coverage=len(ks) / len(KEYS), median=float(np.median(v)), p90=float(np.percentile(v, 90)), moving15_median=float(np.median(v[mv])),
                                globe_same=float(np.median([BASE[k][1] for k in ks])), lid_same=float(np.median([BASE[k][2] for k in ks]))),
           oracle_points_3d=dict(n=len(pos), share_delta_gt_1mm=float(off.mean()), y_up_mm_p10_50_90=np.percentile(pos[off, 1], [10, 50, 90]).tolist(),
                                 forward_mm_p10_50_90=np.percentile(pos[off, 2], [10, 50, 90]).tolist(), share_below_eye_level=float((pos[off, 1] < 0).mean()),
                                 share_ge_2mm_above_eye_level=float((pos[off, 1] >= 2).mean())))
print(json.dumps(out, indent=1)); json.dump(out, open(OUT + "h3_direct.json", "w"), indent=1)
