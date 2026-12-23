"""Item 2a: search for the hot-mirror back-surface ghost of the two saturated rig-LED glints (BN_070622 LEFT, stored frames).
Prediction (hm_optics.ghost_offset_px): the ghost of any object is the same image displaced by about -51 px per mm of plate
thickness along picture x (dy < 1 px), uniform over the field to +-2 px/mm; sign - if the coating faces the eye (main image =
front surface), + if the coating is on the back (main image = back surface, the ghost = the uncoated front surface).
Method: for every stored, non-blink frame with both glints found (spots.npz), cut a band y +-14, x +-300 around each glint
centroid (integer alignment), remove the local background with a 15-px morphological opening (top-hat; the ghost of a ~20-px
glint is a compact spot), and stack (mean, median, and the fraction of frames with a local peak there).  A real ghost sits at
the SAME offset for both glints and in every frame; corneal/lens reflections (P2, P4) sit at different offsets for the two
glints and move with gaze. Writes _scratch/bn/ghost_stack.npz."""
import numpy as np, cv2
S = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/bn/"
sp = np.load(S + "spots.npz"); rows = sp["rows"]; cols = list(sp["cols"]); c = {k: i for i, k in enumerate(cols)}
pf = np.load(S + "perframe.npz"); idx = list(pf["idx"]); X0 = int(pf["X0"]); OFF = 235
fr = np.load(S + "frames.npy", mmap_mode="r"); pos = {g: k for k, g in enumerate(idx)}
HY, HX = 14, 260
acc = {s: [] for s in ("T", "N")}
for r in rows:
    k = pos[int(r[c["g"]])]; a = np.asarray(fr[k]).astype(np.float32); pic = a[:, OFF - X0: OFF - X0 + 1451]
    th = pic - cv2.morphologyEx(pic, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    for s in ("T", "N"):
        x, y = int(round(r[c[s + "_x"]])), int(round(r[c[s + "_y"]]))
        if y - HY < 0 or y + HY + 1 > 1080 or x - HX < 0 or x + HX + 1 > 1451: continue
        acc[s].append(th[y - HY:y + HY + 1, x - HX:x + HX + 1].astype(np.float16))
out = {}
for s in ("T", "N"):
    A = np.array(acc[s], np.float32); out[s + "_mean"] = A.mean(0); out[s + "_median"] = np.median(A, 0)
    out[s + "_p90"] = np.percentile(A, 90, axis=0); out[s + "_n"] = len(A)
    # per-frame row profile at the glint's own row band (+-3), for per-frame ghost amplitude
    out[s + "_prof"] = A[:, HY - 3:HY + 4, :].max(1).astype(np.float16)
np.savez_compressed(S + "ghost_stack.npz", **out)
print({s: out[s + "_n"] for s in ("T", "N")})
