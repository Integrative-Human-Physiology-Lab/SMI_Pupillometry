"""exploratory, after the preregistered look: do the two boundary methods agree better after the correction?  + raw-pixel figure of the upper pupil edge"""
from px_ride_fit import *
Z, st = load(); z = np.load(DAT + "ride_real.npz", allow_pickle=True); R = list(z["R"]); by = {r["k"]: r for r in R}; t = TH + np.pi / 360; deg = np.degrees(TH); up = (deg >= 240) & (deg < 300); D = {n: [] for n in ("raw", "corr", "shift")}; G = []
for r in R:
    q = [np.where(r["free"], r[f"{n}|intensity"] - r[f"{n0}|gradient"], np.nan) for n, n0 in (("raw", "raw"), ("corr", "raw"), ("shift", "raw"))]; q = [v - np.nanmedian(v) for v in q]
    if (np.isfinite(q[0]) & up).sum() < 15: continue
    G.append(Z["gap"][r["k"]]); [D[n].append((np.nanmedian(v[up]), np.sqrt(np.nanmedian(v ** 2)))) for n, v in zip(D, q)]
G = np.array(G); D = {n: np.array(v) for n, v in D.items()}; out = {}
for a, b in ((30, 45), (45, 60), (60, 80), (80, 120), (120, 400), (0, 999)):
    k = (G >= a) & (G < b); out[f"{a}-{b}"] = dict(n=int(k.sum()), **{f"{n}_upper": round(float(np.median(v[k, 0])), 2) for n, v in D.items()}, **{f"{n}_rob_rms": round(float(np.median(v[k, 1])), 2) for n, v in D.items()}); print(a, b, out[f"{a}-{b}"])
print("slope of (intensity - gradient) at the upper arc on lid gap, px per 10 px gap", {n: round(float(np.polyfit(G, v[:, 0], 1)[0] * 10), 3) for n, v in D.items()}); json.dump(out, open(OUT + "ride_methods_agree_exploratory.json", "w"), indent=1)
F = np.load(DAT + "ride_fit.npz"); mm, _ = hour(); fr = []
for tgt in (45, 65, 110):
    k = min((r["k"] for r in R), key=lambda k: abs(Z["gap"][k] - tgt)); fo = [i for i, s in enumerate(st) if k in s][0]; im = grey(mm, Z["i"][k]); c = Z["c"][k]; co = correct(im, smap(Z, k, F["B"][F["fold"][fo]]), float(np.mean(Z["inner"][k]))); x0, y0 = int(c[0]) - 110, int(c[1] - Z["R"][k]) - 30; cell = []
    for lab, I, ov in (("RAW", im, []), ("corrected", co, []), ("RAW + outlines", im, [("raw|gradient", (0, 220, 0)), ("raw|intensity", (0, 0, 255)), ("corr|intensity", (255, 220, 0))])):
        a = crop(I, x0, y0, 220, 70, 4, 2.4, 8)
        for n, col in ov: r = by[k][n]; line(a, c[0] + r * np.cos(t), c[1] + r * np.sin(t), x0, y0, 4, col, 1)
        cell.append(text(a, f"{lab}  g{Z['g'][k]} lid gap {Z['gap'][k]:.0f} px" + ("  green gradient, red intensity, cyan intensity corrected" if ov else "")))
    fr.append(vst(cell))
cv2.imwrite(REV + "14a_lid_riding_shading_edge.png", vst(fr))
L = {f"{a}-{b}": dict(n=int(((G >= a) & (G < b)).sum()), **{n: round(float(np.mean(v[(G >= a) & (G < b), 0] > 5)), 3) for n, v in D.items()}) for a, b in ((30, 45), (45, 60), (60, 80), (80, 120), (120, 400), (0, 999))}; out["share of frames with the intensity outline > 5 px off the gradient one at the upper arc"] = L; print(json.dumps(L)); json.dump(out, open(OUT + "ride_methods_agree_exploratory.json", "w"), indent=1)
