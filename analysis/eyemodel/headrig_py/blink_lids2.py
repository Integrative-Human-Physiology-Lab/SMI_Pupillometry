"""TWO lid lines per blink frame (Valentin 2026-12-22): LASH LINE (anterior lip edge where lashes emerge; anchors lash roots)
and LID BORDER (posterior edge, dark line touching the eyeball; sets shadow / pupil occlusion). Post-pass on blink_lids.py.
Per frame (not CLOSED):
  1. free-shape curve: column-wise Viterbi over the dark-line score map (black-hat + bright-skin-above, as blink_lids) in a
     +-70 px band around blink_lids' curve, smoothness = |change of offset from the reference curve| / 8 per column (31 -> 61 columns over +-1.3 R): curvature is free
     per frame (half-open margins wrap over the corneal bulge and are more curved than the open shape);
  2. a SECOND line: the same Viterbi on the vertically non-max-suppressed map in the bands 20-110 px above / below line 1; accepted if its mean score >= 55 % of
     line 1's. Image order decides: upper = lash line, lower = border.
  3. one line only: labelled by what lies directly below it at the pupil columns - eye (skin above brighter than below, or
     dark pupil grey < 35 within 5-25 px below) -> BORDER, the other one ESTIMATED = border - median separation of the 'both' frames (dashed); otherwise LASH.
Fits: quadratic per line, curvature free per frame (cubic wiggled at the crop ends).
Writes f*_lidBorder.npy, f*_lidLash.npy, blink_lids2.json {frame: {border: measured|estimated, lash: ..., sep_px}}.
usage: blink_lids2.py frames_dir"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lid_two_lines as LT
d = sys.argv[1]; J = json.load(open(d + "/blink_lids.json")); R = 391.0
def maps(z):
    g = z["gray"].astype(np.float32); L = np.log(cv2.GaussianBlur(g, (0, 0), 2.0) + 12.0)
    bh = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((45, 1), np.uint8)) - L, (0, 0), 1.5)
    k = np.zeros((33, 1), np.float32); k[:13] = 1 / 13; k[-13:] = -1 / 13
    sk = np.clip(cv2.filter2D(L, -1, k, anchor=(0, 16)), 0, None)
    return bh / (np.percentile(bh, 95) + 1e-6) + sk / (np.percentile(sk, 95) + 1e-6), L
def viterbi(M, xs, lo, hi, step=2.0, lam=1 / 8.0):
    """best smooth path y(x) with lo[k] <= y <= hi[k]; returns y, mean score"""
    offs = np.arange(0, (hi - lo).max() + step, step); n = len(offs); T = len(xs); S = np.full((T, n), -1e3)
    for k, X in enumerate(xs):
        Y = lo[k] + offs; ok = (Y <= hi[k]) & (Y >= 0) & (Y < M.shape[0]); xi = int(np.clip(X, 0, M.shape[1] - 1))
        S[k, ok] = M[Y[ok].astype(int), xi]
    acc = S[0].copy(); bp = np.zeros((T, n), int)
    for k in range(1, T):
        # penalty on the change of OFFSET from the band's reference curve (lo), not on |dy|: |dy| flattened the arches
        m = acc[None, :] - lam * np.abs(offs[:, None] - offs[None, :])
        bp[k] = m.argmax(1); acc = S[k] + m.max(1)
    j = int(acc.argmax()); path = [j]
    for k in range(T - 1, 0, -1): j = bp[k][j]; path.append(j)
    path = path[::-1]; y = np.array([lo[k] + offs[path[k]] for k in range(T)]); sc = np.array([S[k, path[k]] for k in range(T)])
    return y, float(sc.mean())
out = {}; seps = []
for fs, v in sorted(J.items(), key=lambda kv: int(kv[0])):
    i = int(fs)
    if v["conf"] == "CLOSED": out[i] = dict(conf="CLOSED"); continue
    z = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); x0, y0 = z["crop"][:2]
    if v["conf"] == "HIGH" and np.all(np.isfinite(z["pupil"][:3])):
        # OPEN frames: the Task-1 detector (never the pupil-top / limbus arc, single line = border). The old per-blink pass
        # flipped between the border and the pupil edge on neighbouring open frames (gap jumps ~100 px; f305 -23 vs 24/28)
        Dt = LT.two_lines(z["gray"], tuple(np.array(z["pupil"][:3], float) - [x0, y0, 0]))
        if Dt["border"] is not None:
            np.save(f"{d}/f{i:05d}_lidLash.npy", np.polyfit(Dt["xs"] + x0, Dt["lash"](Dt["xs"]) + y0, 2)); np.save(f"{d}/f{i:05d}_lidBorder.npy", np.polyfit(Dt["xs"] + x0, Dt["border"](Dt["xs"]) + y0, 2))
            out[i] = dict(conf="HIGH", border="measured" if Dt["measured"]["border"] else "estimated", lash="measured" if Dt["measured"]["lash"] else "estimated", src="two_lines"); continue
    M, L = maps(z)
    c0 = np.load(f"{d}/f{i:05d}_lidHO.npy"); px = z["pupil_carried"][0] if np.isfinite(z["pupil_carried"][0]) else 580
    xs = np.linspace(px - 1.3 * R, px + 1.3 * R, 61); xc = np.clip(xs - x0, 0, M.shape[1] - 1); yc = np.polyval(c0, xs) - y0
    y1, s1 = viterbi(M, xc, yc - 70, yc + 70)
    # second line must be a DISTINCT dark line: vertical non-maximum suppression (local max over 9 rows keeps full score,
    # elsewhere 30 %), band starts 20 px away (at 12 px the 'second line' was the first line's shoulder)
    P = np.where(M >= cv2.dilate(M, np.ones((9, 1), np.uint8)) - 1e-6, M, 0.3 * M)
    ya, sa = viterbi(P, xc, y1 - 110, y1 - 20); yb, sb = viterbi(P, xc, y1 + 20, y1 + 110)
    pcx, pcy, pr = z["pupil_carried"][:3]
    if np.isfinite(pr):   # never the pupil-top arc as the lower line (same rule as lid_two_lines)
        cc = np.abs(xs - pcx) < 0.6 * pr
        if cc.sum() > 3 and np.median(np.abs(yb[cc] + y0 - (pcy - np.sqrt(np.maximum(pr ** 2 - (xs[cc] - pcx) ** 2, 0))))) < 12: sb = -1e9
    sec = max((sa, ya, "above"), (sb, yb, "below"), key=lambda t: t[0])
    rec = dict(conf=v["conf"], s1=s1, s2=sec[0])
    if sec[0] >= 0.55 * s1:
        up, lo_ = (sec[1], y1) if sec[2] == "above" else (y1, sec[1]); lash, border = up, lo_; rec.update(border="measured", lash="measured")
        mid = slice(20, 41); seps.append(float(np.median(border[mid] - lash[mid]))); rec["sep_px"] = seps[-1]
    else:
        # one line: is the eye directly below it at the pupil columns? (darker-or-similar region = pupil, or iris texture),
        # versus lashes/skin. Use: mean log brightness 10-40 px below vs 10-40 px above; eye below -> darker than skin above
        mid = range(25, 36); dif = []
        for k in mid:
            xi = int(xc[k]); yy = int(y1[k]); a_ = L[max(yy - 40, 0):max(yy - 10, 1), xi].mean(); b_ = L[yy + 10:yy + 40, xi].mean() if yy + 40 < L.shape[0] else a_
            dif.append(a_ - b_)
        g_ = z["gray"].astype(np.float32); pup = np.median([g_[int(y1[k]) + 5:int(y1[k]) + 25, int(xc[k])].mean() for k in mid if int(y1[k]) + 25 < g_.shape[0]] or [255])
        # border if the eye is directly below: skin above brighter than eye below, OR the dark pupil right under the line
        # (lashes pointing down make the region above dark too - f321)
        border, lash = y1, None; rec.update(border="measured", lash="estimated")   # a single line is the BORDER (as lid_two_lines)
    rec["_lash"], rec["_border"] = lash, border; rec["_xs"], rec["_y0"] = xs, y0; out[i] = rec
S = float(np.median(seps)) if seps else 40.0; print("median lash->border separation %.1f px over %d frames with both lines" % (S, len(seps)))
res = {}
for i, rec in out.items():
    if rec["conf"] == "CLOSED" or rec.get("src") == "two_lines": res[i] = rec; continue
    xs, y0 = rec.pop("_xs"), rec.pop("_y0"); lash, border = rec.pop("_lash"), rec.pop("_border")
    if lash is None: lash = border - S
    if border is None: border = lash + S
    np.save(f"{d}/f{i:05d}_lidLash.npy", np.polyfit(xs, lash + y0, 2)); np.save(f"{d}/f{i:05d}_lidBorder.npy", np.polyfit(xs, border + y0, 2))
    rec["sep_median_px"] = S; res[i] = rec
# TEMPORAL CONSISTENCY of OPEN-frame borders (f76/f78 took the lash line as the single line, 120 px above their neighbours):
# per open frame, the border at the pupil column vs the median of open neighbours within +-3 frames; > 30 px off -> re-search
# the frame's dark-line map within +-25 px of the neighbours' median curve (column-wise path), border marked 'relocated'
opn = sorted(i for i, r in res.items() if r.get("src") == "two_lines")
Bc = {i: np.load(f"{d}/f{i:05d}_lidBorder.npy") for i in opn}
for i in opn:
    nb = [j for j in opn if 0 < abs(j - i) <= 3]
    if len(nb) < 2: continue
    z = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); x0, y0 = z["crop"][:2]; px = float(z["pupil"][0])
    med = np.median([np.polyval(Bc[j], px) for j in nb])
    if abs(np.polyval(Bc[i], px) - med) <= 30: continue
    xs = np.linspace(px - 1.3 * R, px + 1.3 * R, 61); ref = np.median([np.polyval(Bc[j], xs) for j in nb], axis=0) - y0
    M, _ = maps(z); xc = np.clip(xs - x0, 0, M.shape[1] - 1); y1, _ = viterbi(M, xc, ref - 25, ref + 25)
    np.save(f"{d}/f{i:05d}_lidBorder.npy", np.polyfit(xs, y1 + y0, 2)); res[i]["border"] = "relocated"; print("relocated border f%d: %.0f -> %.0f px at the pupil column (neighbours %.0f)" % (i, np.polyval(Bc[i], px), np.polyval(np.polyfit(xs, y1 + y0, 2), px), med))
json.dump(res, open(d + "/blink_lids2.json", "w"), indent=1)
for i in range(303, 334):
    if i in res: r = res[i]; print(i, r["conf"], "border", r.get("border"), "lash", r.get("lash"), "s1 %.2f s2 %.2f" % (r.get("s1", 0), r.get("s2", 0)) if "s1" in r else "", "sep %.0f" % r["sep_px"] if "sep_px" in r else "")
