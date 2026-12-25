"""Frozen test frames per round (PREREG section 3), chosen by rule from the pupil's visible area only. Written once. Also decodes clips from RAW:
sequentially, read-only, by counting frames."""
import os, json, numpy as np, cv2
from scipy.ndimage import minimum_filter1d as mi, maximum_filter1d as ma
from rt_common import *
FULL = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = [RAW + "LEFT_BN_070622V0215_20780207_165810.mp4", RAW + "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]; N0, OFF, HALF = 49380, 235, 12
STATES = ["open", "partly lowered", "closed"]
def states():
    op = np.load(FULL + "frames.npz")["openness"]; st = np.full(len(op), -1); st[(op > .3) & (op < .8) & (mi(op, 7) > .1)] = 1; st[ma(op, 13) <= .06] = 2
    st[(mi(op, 13) >= .92) & (ma(op, 25) - mi(op, 25) >= .15)] = 0; return op, st          # open: with lid motion somewhere in the clip
def pick(ok, st, rng, n=16, gap=45):
    out = []
    for s in (2, 1, 0):
        c = [g for g in rng.permutation(np.where(ok & (st == s))[0])]; k = []; mn = {}
        for cap in (4, 6, 99):                                     # spread over minutes first
            for g in c:
                if len(k) < n and mn.get(g // 1800, 0) < cap and all(abs(g - h) >= gap for h, _ in out) and all(abs(g - h) >= gap for h in k): k.append(int(g)); mn[g // 1800] = mn.get(g // 1800, 0) + 1
        out += [(g, STATES[s]) for g in k]
    return sorted(out)
def write():
    op, st = states(); g = np.arange(len(op)); base = np.isin(g // 9000, [1, 3, 5, 7]) & ~((g > 48095) & (g < 50060)) & ~((g > 62560) & (g < 63640)) & (g > N0 * (g > N0 - 40) + 40) & (g < len(op) - 40)
    for r in (1, 2, 3):
        F = pick(base & (g // 1800 % 3 == r - 1), st, np.random.default_rng(9000 + r)); p = KEYDIR + f"frames_round{r}.json"; assert not os.path.exists(p), "frozen already"
        os.makedirs(KEYDIR, exist_ok=True); json.dump(dict(round=r, note="BN_070622 LEFT global decoded frames; give to the modeller only after the model is frozen", frames=[dict(frame=a, state=b) for a, b in F]), open(p, "w"), indent=1); print(r, {s: sum(b == s for _, b in F) for s in STATES}, "minutes", len({a // 1800 for a, _ in F}))
    F = pick(np.isin(g // 9000, [0, 2]) & (g > 60), st, np.random.default_rng(9100), n=6); json.dump(dict(round="pilot", note="TRAINING blocks: only to debug the builder", frames=[dict(frame=a, state=b) for a, b in F]), open(KEYDIR + "frames_pilot.json", "w"), indent=1)
def clips(frames):
    want = {g + d for g in frames for d in range(-HALF, HALF + 1)}; out = {}
    for part in (0, 1):
        ws = {g - part * N0 for g in want if (g >= N0) == bool(part)}
        if not ws: continue
        cap = cv2.VideoCapture(PARTS[part]); f = 0
        while f <= max(ws) and cap.grab():
            if f in ws: im = cap.retrieve()[1]; out[f + part * N0] = (im[:, :, 1] if im.ndim == 3 else im)[:, OFF:OFF + W].copy()
            f += 1
        cap.release()
    return out
if __name__ == "__main__": write()
