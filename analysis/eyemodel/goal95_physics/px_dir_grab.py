"""All partly closed stretches (openness 0.3-0.85, >= 10 frames) of the EVEN 5-minute blocks + the exempt clips, nasal crop, one sequential read -> data/dir_frames.npz (list of clips)"""
import os, sys, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo_v2")); import numpy as np, cv2, mc2_data as DA; from mc2_grab import PARTS
cv2.setNumThreads(1); OUT = DA.LM + "goal95/physics/data/"; op = np.load(DA.LM + "fullrec/frames.npz")["openness"]; g = np.arange(len(op)); X0, Y0, X1, Y1 = 760, 250, 1451, 1000
ok = ((g // 9000) % 2 == 0) & (op > .3) & (op < .85); w = np.where(ok)[0]; R = [q for q in np.split(w, np.where(np.diff(w) > 8)[0] + 1) if len(q) >= 10]; C = [list(range(49998, 50019)) + list(range(50035, 50050))]
for q in R:
    P = [q] if q[-1] - q[0] <= 60 else [c for _, c in sorted(((-np.std(op[c]), c) for c in np.array_split(q, max(1, len(q) // 40))), key=lambda t: t[0])[:4]]
    for c in P: c = np.array(c); C.append(c[np.unique(np.linspace(0, len(c) - 1, min(30, len(c))).astype(int))].tolist())
C = [[int(x) for x in c] for c in C if c[0] > 40]; s = set(x for c in C for x in c); print("clips", len(C), "frames", len(s), flush=True); A = np.zeros((len(s), Y1 - Y0, X1 - X0), np.uint8); K = []; f = 0
for p in PARTS:
    cap = cv2.VideoCapture(p)
    while f <= max(s) and cap.grab():
        if f in s: im = cap.retrieve()[1]; im = im[:, :, 1] if im.ndim == 3 else im; A[len(K)] = np.clip(DA.clean(im[:, DA.OFF:DA.OFF + DA.W], f)[0], 0, 255)[Y0:Y1, X0:X1].astype(np.uint8); K.append(f)
        f += 1
    cap.release()
np.save(OUT + "dir_frames.npy", A[:len(K)]); json.dump(dict(clips=C, g=K, x0=X0, y0=Y0), open(OUT + "dir_frames.json", "w")); print("got", len(K))
