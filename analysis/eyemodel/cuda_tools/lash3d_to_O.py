"""fullrec lash3d_r3_model (3D strands in the f531 eye frame) -> lid frame of O (closure C1), with the same f531 -> O pose the
closure agent's cl12 eval uses for f531 (rotation about x by rx0 = -M_f531_to_O[1, 2] / 15.5 deg; X_f531 = Rx(rx0) X_O).
Outliers named in the fullrec README dropped (L039, L040, S002). repo .venv, CPU. Writes gh/lash3d_r3_in_O.npz (strands)."""
import numpy as np
z = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/lash3d_r3_model.npz"); M = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/O_ref.npz")["M_f531_to_O"]
rx0 = np.radians(-float(M[1, 2]) / 15.5); c, s = np.cos(rx0), np.sin(rx0); R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
out = []; ids = []; dropped = []
for sid in np.unique(z["strand"]):
    if sid in ("L039", "L040", "S002"): continue
    i = np.where(z["strand"] == sid)[0]; i = i[np.argsort(z["point"][i])]
    if len(i) < 2: continue
    Q = z["Q_ref_mm"][i]
    if np.linalg.norm(Q, axis=1).max() > 30 or np.linalg.norm(Q.max(0) - Q.min(0)) > 15: dropped.append(sid); continue   # implausible (diverged depth)
    out.append(Q @ R); ids.append(sid)                      # R^T X  (row vectors: X @ R)
np.savez_compressed("D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/gh/lash3d_r3_in_O.npz", strands=np.array(out, dtype=object), ids=np.array(ids), rx0_deg=np.degrees(rx0), dropped=np.array(dropped))
print(len(out), "strands; rx0 %.2f deg" % np.degrees(rx0), "dropped", dropped)
