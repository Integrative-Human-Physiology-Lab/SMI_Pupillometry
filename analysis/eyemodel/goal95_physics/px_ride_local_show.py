"""picture: a low-lid frame of each person, fixed-level outline (red) and local half-level outline (green). usage: OUT.png"""
from px_ride_local_iter import *
if __name__ == "__main__":
    t = TH + np.pi / 360; col = []
    for r in ("port", "LUL", "NSL", "DBL"):
        z = np.load(DAT + f"ride_real_cross_{r}.npz", allow_pickle=True)["R"]; L = np.load(DAT + f"ride_local_iter_{r}.npz"); Z = data(r); lo = np.flatnonzero(L["G"] < 60); e = np.array([np.nanmean(np.abs(z[i]["raw|intensity"] - L["nograd"][i])[210:330]) for i in lo]); i = lo[np.argsort(-np.nan_to_num(e))[int(.12 * len(lo))]]; k = int(z[i]["k"]); im = picture(r, Z["i"][k]); cx, cy = Z["c"][k]; q = []
        for v, c_, n in ((z[i]["raw|intensity"], (60, 60, 255), "one fixed grey level"), (L["nograd"][i], (0, 220, 0), "level taken beside each point")):
            a = cv2.resize(cv2.cvtColor(u8((im - 10) * 2.4), cv2.COLOR_GRAY2BGR), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for j in np.flatnonzero(np.isfinite(v)): cv2.circle(a, (int(2 * (cx + v[j] * np.cos(t[j]))), int(2 * (cy + v[j] * np.sin(t[j])))), 3, c_, -1, cv2.LINE_AA)
            a = cv2.copyMakeBorder(a, 700, 700, 700, 700, cv2.BORDER_CONSTANT); x0, y0 = int(2 * (cx - 300)) + 700, int(2 * (cy - 310)) + 700; a = cv2.resize(a[y0:y0 + 1200, x0:x0 + 1200], None, fx=.42, fy=.42, interpolation=cv2.INTER_AREA); cv2.rectangle(a, (0, 0), (a.shape[1], 30), (0, 0, 0), -1); cv2.putText(a, ("%s: " % NAME.get(r, r)[:2]) + n, (8, 21), 0, .62, (255, 255, 255), 1, cv2.LINE_AA); q.append(a)
        col.append(np.vstack(q)); print(r, "frame", int(Z["g"][k]), "gap %.0f" % Z["gap"][k], "diameter %.1f -> %.1f px" % (dia(z[i]["raw|intensity"], 1), dia(L["nograd"][i], 1)))
    cv2.imwrite(__import__("sys").argv[1], np.hstack(col))
