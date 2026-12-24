import json, numpy as np, cv2, mc_geom as MG, mc_views as MV, mc_eval as ME
A = MG.anchors(); RL = MG.RootLine(A); v = MV.load_view("R19_t10"); pr = ME.Pred(v, RL)
sw = json.load(open(MG.OUT + "sweeps/sweep_A_tn_s11.json")); z = np.load(MG.OUT + "anchor_marks.npz"); MA = z["marks_refined"]
k = int(np.argmax(sw["weights"])); M = np.r_[MA, np.array(sw["particles"][k]).reshape(-1, 13)]
ip = pr.image(ME.chunks_marks(M, RL), np.zeros(3)); P, wv, rho, _ = MG.anchor_polylines(A); idt = pr.image(ME.chunks_poly(P, wv, rho), np.zeros(3)); ob = v["obs"]
m = np.ones_like(ob, np.float32)
hp = lambda a: np.clip(128 + 4 * ME.hp_full(a.astype(np.float32), m, 3.0), 0, 255).astype(np.uint8)
y0, y1 = 0, 330
row1 = np.hstack([np.clip(ob[y0:y1], 0, 255).astype(np.uint8), hp(ob)[y0:y1]]); row2 = np.hstack([hp(ip)[y0:y1], hp(idt)[y0:y1]])
out = np.vstack([row1, row2]); out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
for t, (x, y) in [("raw R19_t10", (5, 18)), ("high-pass raw", (731, 18)), ("high-pass: anchors + sweep A best particle", (5, 348)), ("high-pass: detector strands rigid", (731, 348))]: cv2.putText(out, t, (x, y), 0, 0.55, (0, 255, 255), 1)
cv2.imwrite(MG.OUT + "_scratch/look_R19_t10.png", out)
