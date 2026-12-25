"""Backgrounds for round 0c: clips in which the lid moves against the visible eye, from the zone the exclusions already took out of the test
(>= 90 frames from every drawn test frame, no frame of a round 0b clip). RAW sequential, read-only. Line statistics: those of round 0b."""
import pickle
from rt_common import *
import rt_frames as FR, rt_plant_data as PD, rt_motion as MO
from scipy.ndimage import minimum_filter1d as mi, maximum_filter1d as ma
MINMOVE = 30.0            # px, lid against eye within the clip; the same for every class
def main():
    op, _ = FR.states(); g = np.arange(len(op)); z = np.zeros(len(op), bool); far = np.ones(len(op), bool)
    for a, b, _ in json.load(open(KEYDIR + "exclusions.json"))["ranges"]: z[max(0, a - 60):b + 61] = True
    for r in (1, 2):
        for f in json.load(open(KEYDIR + f"frames_round{r}.json"))["frames"]: far[max(0, f["frame"] - 90):f["frame"] + 91] = False
    for i in json.load(open(KEYDIR + "round0b/key.json"))["items"].values(): far[max(0, i["frame"] - 25):i["frame"] + 26] = False
    ok = z & far & (g // 9000 % 2 == 1) & (g > 40) & (g < len(op) - 40) & (np.abs(g - FR.N0) > 40) & (ma(op, 25) - mi(op, 25) >= .3) & (mi(op, 25) >= .1) & (op > .45); c = [int(x) for x in np.random.default_rng(9300).permutation(np.where(ok)[0])]
    M = PD.margins(c); k = []
    for x in c:
        if M.get(x) is not None and not banned(x) and all(abs(x - h) >= 30 for h in k) and len(k) < 110: k.append(x)
    print("clips to decode", len(k), flush=True); V = FR.clips(k); bg = []; mv = []
    for x in k:
        F = [V[x + d] for d in range(-FR.HALF, FR.HALF + 1)]; a = FR.HALF; eye = MO.eye_motion(F, a, M[x], 0); lid = MO.lid_motion(F, a, M[x], 900, 0); q = sorted(set(eye) & set(lid)); m = MO.rng2([lid[i] - eye[i] for i in q]); mv.append((len(q), m))
        if len(q) >= 13 and m >= MINMOVE: bg.append((x, "partly lowered" if op[x] < .8 else "open"))
    mv = np.array(mv); print("frames both tracked p10/50/90", np.percentile(mv[:, 0], [10, 50, 90]), "lid against eye px", np.round(np.percentile(mv[:, 1], [10, 25, 50, 75, 90])), "usable", len(bg), {s: sum(b == s for _, b in bg) for s in FR.STATES})
    S = pickle.load(open(ROOT + "_work/plant.pkl", "rb"))["S"]; pickle.dump(dict(bg=bg, V={x + d: V[x + d] for x, _ in bg for d in range(-FR.HALF, FR.HALF + 1)}, M={x: M[x] for x, _ in bg}, S=S), open(ROOT + "_work/motion.pkl", "wb")); print("DATA DONE")
if __name__ == "__main__": main()
