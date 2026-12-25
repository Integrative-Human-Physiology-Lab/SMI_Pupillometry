"""Are the streak refusals a measuring artefact? Contrast / noise of every offered line with other widths, line parts and seeds (report only)."""
import json, numpy as np
from rt_common import *
import rt_streaks as S, rt_frames as FR, rt_plant_data as PD, rt_plant_motion as PM
J = json.load(open(S.SRC))["items"]; V = FR.clips(sorted({i["frame"] for i in J})); K = json.load(open(KEYDIR + "round0c/key.json"))["items"].values(); c = [i["cn"] for i in K if i["cls"] == "shadow"]; print("0c planted shadows c/n min/median", min(c), np.median(c)); pan = []
for i in J:
    im = V[i["frame"]]; P = resample(np.array(i["polyline_raw"], float) - (235, 0), 1.0); n = min(len(P), 110); M = smooth(P[(len(P) - n) // 2:][:n]); A, sg = PD.fit(im, M, 14., 34); f = lambda Q, off, s=1: PM.cn(im, Q, off, np.random.default_rng(s)); o0 = max(9, 2.4 * sg)
    var = {f"flank {o}": round(f(M, o), 2) for o in (9, 14, 20, 28)}; part = [round(f(Q, o0), 2) for Q in np.array_split(M, 2) if len(Q) > 10]; seeds = [f(M, o0, s) for s in range(6)]
    print(i["id"], "depth %.1f sigma %.1f" % (A, sg), "contrast %.1f" % line_contrast(im, M, o0), "c/n %.2f (seeds %.2f-%.2f)" % (np.median(seeds), min(seeds), max(seeds)), var, "halves", part, "below lid", None)
    v, g = crop(im, *M.mean(0), 240, 180, 480); pan.append(np.hstack([v, draw(v, g, M, COL["yellow"], 1)])); cv2.putText(pan[-1], i["id"], (6, 20), 0, .6, (255, 255, 255), 1)
pan += [pan[0] * 0]; cv2.imwrite(ROOT + "_work/sc.png", np.vstack([np.hstack(pan[j:j + 2]) for j in range(0, 12, 2)]))
