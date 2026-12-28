"""6 random scored low-lid test frames per eye with the new outline, for the yes / no look"""
from px_local_start import *
if __name__ == "__main__":
    rg = np.random.default_rng(0); t = TH + np.pi / 360; S = []
    for s, e in EYES_:
        tag = s.split("_")[0] + e[0]; F = list(np.load(DAT + f"local_test5_{tag}.npy", allow_pickle=True)); g = np.load(DAT + f"local_cache_{tag}_g.npy"); A_ = np.load(DAT + f"local_cache_{tag}.npy", mmap_mode="r"); o, K, n = summary(tag, F); L = [f for f in K if f["ref"]["gap"] / scale(tag) < 60]; row = []
        for f in [L[i] for i in sorted(rg.choice(len(L), min(6, len(L)), replace=False))]:
            q = f["new"]; a = cv2.cvtColor(u8((A_[f["i"]].astype(np.float32) - 8) * 1.9), cv2.COLOR_GRAY2BGR); c = q.get("c", f["ref"]["c"]); R = q.get("R", f["ref"]["R"])
            if "v" in q:
                for j in np.flatnonzero(np.isfinite(q["v"])): cv2.circle(a, (int(c[0] + q["v"][j] * np.cos(t[j])), int(c[1] + q["v"][j] * np.sin(t[j]))), 2, (0, 230, 0) if f["ok"] else (0, 140, 255), -1, cv2.LINE_AA)
            h = int(max(R * 1.35, 110)); a = cv2.copyMakeBorder(a, 500, 500, 500, 500, cv2.BORDER_CONSTANT)[int(c[1]) - h + 500:int(c[1]) + h + 500, int(c[0]) - h + 500:int(c[0]) + h + 500]; a = cv2.resize(a, (330, 330), interpolation=cv2.INTER_AREA); cv2.putText(a, "%s %d gap %.0f%s" % (tag, g[f["i"]], f["ref"]["gap"], "" if f["ok"] else " REJ"), (5, 16), 0, .48, (0, 255, 255), 1, cv2.LINE_AA); row.append(a)
        while len(row) < 6: row.append(np.zeros((330, 330, 3), np.uint8))
        S.append(np.hstack(row))
    cv2.imwrite(OUT + "tmp/local_look_a.png", np.vstack(S[:6])); cv2.imwrite(OUT + "tmp/local_look_b.png", np.vstack(S[6:]))
