"""picture: low-lid real frames, intensity outline before and after the shadow correction. usage: px_ride_show.py OUT.png [REC]"""
import os, sys
if len(sys.argv) > 2: os.environ["REC"] = sys.argv[2]
from px_ride_fit import *
if __name__ == "__main__":
    Z, st = load(); F = np.load(DAT + f"ride_fit{TAG}.npz"); R = {r["k"]: r for r in np.load(DAT + f"ride_real{TAG}.npz", allow_pickle=True)["R"]}; t = TH + np.pi / 360; C = []
    for i, s in enumerate(st):
        for k in s:
            r = R[int(k)]; e = np.nanmean((r["raw|intensity"] - r["raw|gradient"])[240:300]); C.append((e, int(k), i))
    C = [c for c in C if np.isfinite(c[0])]; C.sort(reverse=True); pick = []; seen = set()
    for q in (.02, .08, .16):
        for c in C[int(q * len(C)):]:
            if c[2] not in seen or len(seen) >= len(st): pick.append(c); seen.add(c[2]); break
    rows_ = []
    for e, k, i in pick:
        im = pic_of(Z, k); S = smap(Z, k, F["B"][F["fold"][i]]); fl = float(np.mean(Z["inner"][k])); cx, cy = Z["c"][k]; q = []
        for P, key, col, n in ((im, "raw|intensity", (0, 0, 255), "as recorded"), (correct(im, S, fl), "corr|intensity", (0, 200, 0), "shadow removed")):
            a = cv2.cvtColor(u8((P - 10) * 2.6), cv2.COLOR_GRAY2BGR); r = R[k][key]; ok = np.isfinite(r); a = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for j in np.flatnonzero(ok): cv2.circle(a, (int(2 * (cx + r[j] * np.cos(t[j]))), int(2 * (cy + r[j] * np.sin(t[j])))), 2, col, -1, cv2.LINE_AA)
            x0, y0 = int(2 * (cx - 330)), int(2 * (cy - 330)); a = cv2.copyMakeBorder(a, 700, 700, 700, 700, cv2.BORDER_CONSTANT)[y0 + 700:y0 + 1960, x0 + 700:x0 + 2020]; a = cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); cv2.putText(a, n, (14, 32), 0, .85, (255, 255, 255), 2, cv2.LINE_AA); q.append(a)
        rows_.append(np.vstack(q)); print("frame", int(Z["g"][k]), "gap %.0f" % Z["gap"][k], "upper edge off by %.1f px -> %.1f" % (e, np.nanmean((R[k]["corr|intensity"] - R[k]["raw|gradient"])[240:300])))
    cv2.imwrite(sys.argv[1], np.hstack(rows_))
