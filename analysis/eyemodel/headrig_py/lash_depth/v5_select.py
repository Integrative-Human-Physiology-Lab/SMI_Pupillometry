"""summarise the clip scans: per clip, epochs with lid-borne streaks (>= MINPX px beyond 20 px under the border), their gaze
(pupil-blob shift vs L Scratch f531) and glint midpoint shift (head-in-goggle flag); choose epochs = clusters of distinct gaze"""
import json, glob, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import v5_epochs as E5
MINPX = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
allr = []
LS = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4/scan_BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json"))
ref = [r for r in LS["refs"] if r["frame"] == 530][0]; P0 = np.array(ref["pupil"][:2]); G0 = np.mean(ref["glints"], 0)
def pose(r):
    """pupil (virtual, ~9.9 mm from the globe centre) moves T + 9.9 th; glint (~ cornea centre of curvature, 5.96 mm) moves T + 5.96 th
    -> rotation th (deg) and eye TRANSLATION T in the goggle (mm), both per axis, relative to L Scratch f530"""
    if not r.get("glints"): return None, None
    dp = (np.array(r["pupil"][:2]) - P0) / 68.9; dg = (np.mean(r["glints"], 0) - G0) / 68.9; th = (dp - dg) / (9.9 - 5.96); T = dg - 5.96 * th
    return np.degrees(th).round(2).tolist(), T.round(3).tolist()
for p in sorted(glob.glob("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4/scan_BN_*.json")):
    J = json.load(open(p)); ok = [r for r in J["refs"] if r.get("ok")]
    good = [r for r in ok if r["lid_borne_px_gt20"] >= MINPX]
    for r in good: r["clip"] = J["clip"]; r["gaze"] = E5.gaze_of(r["pupil"]); g = r.get("glints"); r["glint_mid"] = None if not g else list(np.mean(g, 0)); r["rot_deg"], r["trans_mm"] = pose(r); allr.append(r)
    gz = np.array([E5.gaze_of(r["pupil"]) for r in ok]) if ok else np.zeros((0, 2))
    print(J["clip"][38:], "refs", len(J["refs"]), "ok", len(ok), "with streaks", len(good), "| gaze x range %s y range %s" % (np.percentile(gz[:, 0], [2, 98]).round(1) if len(gz) else "-", np.percentile(gz[:, 1], [2, 98]).round(1) if len(gz) else "-"))
json.dump(allr, open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4/v5_candidates.json", "w"))
print("candidates", len(allr))
import collections
by = collections.defaultdict(list)
for r in allr: by[r["clip"][38:]].append(r)
for c, rr in by.items():
    T = np.array([r["trans_mm"] for r in rr if r["trans_mm"]]); th = np.array([r["rot_deg"] for r in rr if r["rot_deg"]])
    print(c, "n", len(rr), "rot deg median", np.median(th, 0).round(1) if len(th) else None, "trans mm median", np.median(T, 0).round(2) if len(T) else None, "best lid-borne", max(r["lid_borne_px_gt20"] for r in rr))
