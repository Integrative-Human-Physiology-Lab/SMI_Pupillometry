"""Baby glints / 8-o'clock spot in every recording: the 8 RIG_REFIT picture crops per recording (right eyes are stored flipped to the
left-eye convention, x -> 1919 - x), aligned on each glint of the pair and scaled to BN's separation (480 px); median top-hat stack;
peaks near the glint; contact sheet with BN-derived offsets marked (P2 of each LED, S = the 8-o'clock spot, N2)."""
import numpy as np, cv2, glob, os, json
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; O = "D:/Komisaruk_Lab/Iris Study/UNITY_HELP/look_fixes_work/"
SEP0 = 480.0; H = 90; K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
# BN_070622_L offsets (picture px, left-eye convention), relative to the glint they are rigid with
OFF = {"n": {"P2_n": (-38, 3), "S": (18, 26.6), "N2": (64, -1)}, "t": {"P2_t": (41, -1)}}
res = {}; rows_img = []
for f in sorted(glob.glob(RR + "crops/*.npz")):
    rid = os.path.basename(f)[:-4]; C = np.load(f); P = np.load(RR + "glints/%s_pairs.npz" % rid)["rows"]
    st = {"t": [], "n": []}; raw = {"t": [], "n": []}; seps = []
    for k in C.files:
        i = np.where(P[:, 0] == int(k))[0]
        if len(i) == 0 or not np.isfinite(P[i[0], 5]) or not np.isfinite(P[i[0], 7]): continue
        p = P[i[0]]; g = C[k].astype(np.float32); s = float(np.hypot(p[7] - p[5], p[8] - p[6])); sc = SEP0 / s; seps.append(s)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, K)
        for gl, (xi, yi) in (("t", (p[5] - 235, p[6])), ("n", (p[7] - 235, p[8]))):
            M = np.float32([[sc, 0, H - sc * xi], [0, sc, H - sc * yi]])
            st[gl].append(cv2.warpAffine(th, M, (2 * H + 1, 2 * H + 1), flags=cv2.INTER_LINEAR)); raw[gl].append(cv2.warpAffine(g, M, (2 * H + 1, 2 * H + 1), flags=cv2.INTER_LINEAR))
    if not seps: res[rid] = "no glint pair in the crops"; continue
    r = {"n_frames": len(seps), "sep_px": round(float(np.median(seps)), 1)}; tiles = []
    for gl in "tn":
        m = np.median(np.array(st[gl]), 0); mr = np.median(np.array(raw[gl]), 0)
        # control level: top-hat median over a ring 30-80 px, excluding the glint core
        yy, xx = np.mgrid[-H:H + 1, -H:H + 1]; ring = (np.hypot(xx, yy) > 30) & (np.hypot(xx, yy) < 80); ctl = float(np.percentile(m[ring], 95))
        for nm, (dx, dy) in list(OFF[gl].items()) + [(nm + "_mirror", (-dx, dy)) for nm, (dx, dy) in OFF[gl].items()]:
            x, y = int(round(H + dx)), int(round(H + dy)); w = m[y - 5:y + 6, x - 5:x + 6]
            fr = [float(a[y - 5:y + 6, x - 5:x + 6].max()) for a in st[gl]]
            r[gl + ":" + nm] = dict(stack_tophat=round(float(w.max()), 1), ring_p95=round(ctl, 1), frames_above_15=int(sum(v > 15 for v in fr)), raw_peak=round(float(mr[y - 5:y + 6, x - 5:x + 6].max()), 0))
        lg = np.clip(255 * np.log1p(np.clip(mr - 6, 0, None)) / np.log(250), 0, 255).astype(np.uint8); t = cv2.cvtColor(lg, cv2.COLOR_GRAY2BGR)
        for nm, (dx, dy) in OFF[gl].items():
            col = {"P2_n": (0, 165, 255), "P2_t": (0, 165, 255), "S": (255, 255, 0), "N2": (255, 0, 255)}[nm]
            cv2.circle(t, (int(H + dx), int(H + dy)), 9, col, 1)
        tiles.append(t)
    res[rid] = r
    row = np.hstack([tiles[0], np.zeros((2 * H + 1, 6, 3), np.uint8), tiles[1]]); row = cv2.resize(row, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
    lab = np.zeros((26, row.shape[1], 3), np.uint8); cv2.putText(lab, "%s  (%d frames, sep %.0f px)  left: glint t   right: glint n" % (rid, len(seps), np.median(seps)), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    rows_img.append(np.vstack([lab, row]))
json.dump(res, open(O + "contact.json", "w"), indent=1)
cols = 3; W = rows_img[0].shape[1]; Hh = rows_img[0].shape[0]; n = len(rows_img); sheet = np.zeros(((n + cols - 1) // cols * Hh + 60, cols * W, 3), np.uint8)
for i, im in enumerate(rows_img): sheet[(i // cols) * Hh:(i // cols + 1) * Hh, (i % cols) * W:(i % cols + 1) * W] = im
cv2.putText(sheet, "8-frame median, aligned on each glint, scaled to BN's glint separation (480 px); log stretch. Right eyes flipped to the left-eye convention (RIG_REFIT).", (8, sheet.shape[0] - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
cv2.putText(sheet, "orange o: P2 (BN offset)   cyan o: S, the '8 o'clock' spot (BN offset)   magenta o: N2 (BN offset)", (8, sheet.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite("D:/Komisaruk_Lab/Iris Study/UNITY_HELP/BABY_GLINTS_ALL_SUBJECTS.png", sheet)
for k, v in res.items():
    if isinstance(v, str): print(k, v); continue
    print("%-15s n%d sep%4.0f | " % (k, v["n_frames"], v["sep_px"]) + "  ".join("%s %.0f/%.0f(%d)" % (q, v[q]["stack_tophat"], v[q]["ring_p95"], v[q]["frames_above_15"]) for q in v if ":" in q))
