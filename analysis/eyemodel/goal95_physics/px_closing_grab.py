"""Raw frames of the partly closed stretches named by the coordinator (exempt f531 clip, C1; even block 4), one sequential read. -> data/closing.npy (uint8 cleaned), data/closing_g.npy"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo_v2")); import numpy as np, cv2, mc2_data as DA; from mc2_grab import PARTS
cv2.setNumThreads(1); OUT = DA.LM + "goal95/physics/data/"; RG = [(42610, 42650), (42700, 42738), (42943, 43002), (49998, 50018), (50035, 50049), (63449, 63530)]; G = [g for a, b in RG for g in range(a, b + 1)]; s = set(G); f = 0; A = []; K = []
for p in PARTS:
    cap = cv2.VideoCapture(p)
    while f <= G[-1] and cap.grab():
        if f in s: im = cap.retrieve()[1]; im = im[:, :, 1] if im.ndim == 3 else im; A.append(np.clip(DA.clean(im[:, DA.OFF:DA.OFF + DA.W], f)[0], 0, 255).astype(np.uint8)); K.append(f)
        f += 1
    cap.release()
np.save(OUT + "closing.npy", np.array(A)); np.save(OUT + "closing_g.npy", np.array(K)); print(len(K), "of", len(G))
