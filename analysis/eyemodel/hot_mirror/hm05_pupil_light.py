"""Item 5: does visible/room light reach the image through (or around) the hot mirror?  The R/L Pupil tasks shine a light into
one eye from 25 cm for 20 s. Any near-IR in that light that passes the plate (transmission T in the camera band) lights the
skin and sclera and steps the image brightness up at light ON and down at light OFF, within one frame. The pupillary
constriction changes only the central dark area, with a 0.2-0.5 s latency and a smooth time course.
Per clip (TASK_CLIPS, every subject, both eyes, both tasks): per frame, the mean of a 16x12 grid over the picture and the dark
(pupil) fraction. Writes _scratch/pupil_light.npz."""
import cv2, numpy as np, glob, os, json
TC = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/"
OUT = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/"
res = {}
for v in sorted(glob.glob(TC + "*/*_Pupil.mp4")):
    cap = cv2.VideoCapture(v); G = []; D = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = f[:, :, 1]; nz = np.where(g.max(0) > 0)[0]
        a = g[:, 235:1686] if g.shape[1] == 1920 else g
        G.append(cv2.resize(a, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32))
        c = a[150:930, 300:1150]; D.append(float((c[::4, ::4] < 40).mean()))
    meta = json.load(open(v.replace(".mp4", ".json")))
    res[os.path.basename(v)] = dict(G=np.array(G), D=np.array(D), meta=meta)
    print(os.path.basename(v), len(G), flush=True)
np.savez_compressed(OUT + "pupil_light.npz", **{k + "__G": r["G"] for k, r in res.items()}, **{k + "__D": r["D"] for k, r in res.items()},
                    meta=json.dumps({k: r["meta"] for k, r in res.items()}))
