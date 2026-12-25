"""Measures the real lines on every third background frame (all lines that pass the visibility rule, faint ones included) and replaces the
lash / streak statistics in _work/plant.pkl; the lash shapes stay those of the training frames."""
import pickle, numpy as np
from rt_common import *
import rt_round1 as R1, rt_plant_data as PD
def one(im, y, s):
    dom = np.array([[70, 60], [W - 70, 60], [W - 70, H - 60], [70, H - 60]], float); L = R1.ridges(im, dom, pct=50); la, st = [], []
    for P in L:
        dy = float(np.median(P[:, 1] - y[np.clip(P[:, 0].astype(int), 0, W - 1)])); A, sg = PD.fit(im, P)
        if 1 <= sg <= 4.5 and ((-190 < dy < 10) if s != "closed" else (-20 < dy < 260)): la.append((A, sg, PD.spacing(P, L), np.median([line_contrast(im, h) for h in np.array_split(smooth(P), 3)])))
    if s != "closed":
        c = np.full((H, W), 90, np.uint8); z = cv2.resize(im, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA); c[:z.shape[0], :z.shape[1]] = z
        for P in R1.ridges(c, dom * .4, 22, 50):
            P = P / .4; dy = np.median(P[:, 1] - y[np.clip(P[:, 0].astype(int), 0, W - 1)]); T = np.abs(tang(smooth(P))[:, 1]).mean()
            if 25 < dy < 230 and (P[:, 0].mean() < 300 or P[:, 0].mean() > 850) and T > .5 and PD.inside_eye(im, P): A, sg = PD.fit(im, P, 14., 34); st.append((A, sg, np.nan, np.median([line_contrast(im, h, max(9, 2.4 * sg)) for h in np.array_split(smooth(P), 3)])))
    return la, st
if __name__ == "__main__":
    f = ROOT + "_work/plant.pkl"; Z = pickle.load(open(f, "rb")); la, st = [], []
    for g, s in Z["bg"][::3]: a, b = one(Z["V"][g], Z["M"][g], s); la += a; st += b
    Z["S"]["lash"], Z["S"]["streak"] = la, st
    for k in ("lash", "streak"): q = np.array(Z["S"][k]); print(k, len(q), "depth", np.round(np.percentile(q[:, 0], [10, 50, 90]), 1), "sigma", np.round(np.percentile(q[:, 1], [10, 50, 90]), 2), "contrast against flanks", np.round(np.percentile(q[:, 3], [10, 50, 90]), 1), "spacing", np.round(np.percentile(q[:, 2][np.isfinite(q[:, 2])], [10, 50, 90]), 1) if k == "lash" else "", "shapes", len(Z["S"]["shapes"]))
    pickle.dump(Z, open(f, "wb"))
