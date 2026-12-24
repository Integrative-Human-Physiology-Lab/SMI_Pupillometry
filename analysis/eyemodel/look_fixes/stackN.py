"""N-aligned and T-aligned 2D top-hat stacks over BN's hour (HOT_MIRROR frames.npy, every 15th frame; spots.npz tracks)."""
import numpy as np, cv2, json
D = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/bn/"; O = "D:/Komisaruk_Lab/Iris Study/UNITY_HELP/look_fixes_work/"
S = np.load(D + "spots.npz"); cols = list(S["cols"]); R = S["rows"]; c = {k: i for i, k in enumerate(cols)}
F = np.load(D + "frames.npy", mmap_mode="r"); H = 70
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)); out = {}
for g_ in "TN":
    st, raw, gz = [], [], []
    for r in R:
        k = int(r[c["g"]]) // 15; x, y = r[c[g_ + "_x"]], r[c[g_ + "_y"]]
        if not np.isfinite(x) or k >= F.shape[0]: continue
        xi, yi = int(round(x)) + 145, int(round(y))
        if yi - H < 0 or yi + H + 1 > 1080: continue
        w = np.asarray(F[k, yi - H:yi + H + 1, xi - H:xi + H + 1]).astype(np.float32)
        st.append(cv2.morphologyEx(w, cv2.MORPH_TOPHAT, K)); raw.append(w); gz.append([r[c["lim_x"]] - x, r[c["lim_y"]] - y])
    st = np.array(st); raw = np.array(raw); gz = np.array(gz)
    np.savez_compressed(O + "stack_%s.npz" % g_, med=np.median(st, 0), p75=np.percentile(st, 75, 0), rawmed=np.median(raw, 0), gz=gz, st=st.astype(np.float16))
    print(g_, len(st))
