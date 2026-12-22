"""v10 step 1: CANDIDATE shadow-clump / caster picks for every reopening of BN L Scratch (blinks 85, 315, 784, 1086, 1243, 1551),
for Valentin / the coordinator to verify BY EYE before any fitting. FULL-FRAME px in the sheets and the json.
Per reopening (first frame with a pupil .. +13):
  lid border: lid_two_lines while the lid moves fast; from the first frame whose border moves < 15 px and lies below the limbus
  top (not in the lash band), temporal tracking (+-25 px of the previous border) - the procedure checked by eye on blink 85;
  band-pass image (Gaussian 2 - Gaussian 30 px, highlights > 200 replaced by the local median);
  shadow candidates in the LAST frame: dark band-pass blobs (smoothed 12 px, local minima < -4) 25-200 px under the border, on
  the globe, in three lid segments (temporal x < cx - 250, central |x - cx| < 250, nasal x > cx + 250); each tracked backwards
  as a 110 px template (predictor = the border's own displacement at that column, +-30 px, NCC >= 0.4);
  lid-borne test: the track's frame-to-frame displacement vs the border displacement (same column) and vs the pupil's:
  ratio_lid = |d_track - d_border| / |d_track - d_pupil| < 0.6;
  caster: a 110 x 100 template centred 100 px above the shadow (in the lash band), tracked the same way;
  score = contrast x mean NCC x number of tracked frames; the best 2 per segment kept (>= 80 px apart).
Writes v4/v10_picks.json and v4/v10_picks_blink<N>.png. usage: v10_picks.py"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, border_fix as BF
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; OFF = 235
M = np.load(f"{OUT}/_clip_LScratch_u8.npy", mmap_mode="r")
BLINKS = {85: 90, 315: 321, 784: 787, 1086: 1090, 1243: 1247, 1551: 1555}
def bp(g):
    g = g.astype(np.float32); med = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21).astype(np.float32); g = np.where(g > 200, med, g)
    return cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 30)
def borders(f0, n=14):
    out = {}; prev = None; tracking = False; X = np.arange(1451.0)
    for f in range(f0, f0 + n):
        g = np.array(M[f]); p = BF.LT.pupil(g)
        if p is None: continue
        if tracking and prev is not None: b, _ = BF.track(g, prev, p)
        else:
            b = BF.LT.two_lines(g, p)["border"]
            if b is None: continue
            if prev is not None and abs(b(p[0]) - prev(p[0])) < 15 and b(p[0]) > p[1] - 391 - 20: tracking = True
        prev = b; out[f] = dict(p=p, b=b(X).astype(np.float32))
    return out
def track_back(B, frames, c, bdr, pupils, w=110, h=110, sr=30):
    pos = {frames[-1]: np.array(c, float)}; ncc = {}; T = B[frames[-1]][int(c[1]) - h // 2:int(c[1]) + h // 2, int(c[0]) - w // 2:int(c[0]) + w // 2]
    if T.shape != (h, w): return pos, ncc
    p = np.array(c, float)
    for f in reversed(frames[:-1]):
        nxt = min(pos); x = int(np.clip(p[0], 0, 1450)); pred = p + [0, bdr[f][x] - bdr[nxt][x]]
        x0, y0 = int(pred[0]) - w // 2 - sr, int(pred[1]) - h // 2 - sr
        if y0 < 0 or x0 < 0: break
        S = B[f][y0:y0 + h + 2 * sr, x0:x0 + w + 2 * sr]
        if S.shape != (h + 2 * sr, w + 2 * sr): break
        r = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED); _, mx, _, (i, j) = cv2.minMaxLoc(r)
        if mx < 0.4: break
        p = np.array([x0 + i + w // 2, y0 + j + h // 2], float); pos[f] = p; ncc[f] = float(mx); T = B[f][int(p[1]) - h // 2:int(p[1]) + h // 2, int(p[0]) - w // 2:int(p[0]) + w // 2]
        if T.shape != (h, w): break
    return pos, ncc
def picks_for(blink, f0):
    BD = borders(f0); frames = sorted(BD)
    if len(frames) < 6: return dict(blink=blink, ok=False)
    B = {f: bp(np.array(M[f])) for f in frames}; bdr = {f: BD[f]["b"] for f in frames}; pup = {f: np.array(BD[f]["p"][:2]) for f in frames}
    last = frames[-1]; cx, cy, r = BD[last]["p"]; Bs = cv2.GaussianBlur(B[last], (0, 0), 12); yy, xx = np.mgrid[0:1080, 0:1451]; bd = yy - bdr[last][None, :]
    mn = (Bs == cv2.erode(Bs, np.ones((41, 41), np.uint8))) & (Bs < -4) & (bd > 25) & (bd < 200) & (np.hypot(xx - cx, yy - cy) > r + 20) & (xx > 70) & (xx < 1380)
    ys, xs = np.where(mn); cands = []
    for x, y in zip(xs, ys):
        seg = "temporal" if x < cx - 250 else ("nasal" if x > cx + 250 else "central")
        sp, sn = track_back(B, frames, (x, y), bdr, pup)
        if len(sp) < 5: continue
        fs = sorted(sp); d_t = np.array([sp[b_] - sp[a_] for a_, b_ in zip(fs[:-1], fs[1:])]); d_b = np.array([[0, bdr[b_][int(sp[b_][0])] - bdr[a_][int(sp[a_][0])]] for a_, b_ in zip(fs[:-1], fs[1:])]); d_p = np.array([pup[b_] - pup[a_] for a_, b_ in zip(fs[:-1], fs[1:])])
        rl = float(np.linalg.norm(d_t - d_b) / (np.linalg.norm(d_t - d_p) + 1e-6))
        cc = (x, y - 100); cp_, cn_ = track_back(B, frames, cc, bdr, pup, h=100)
        if rl > 0.6 or len(cp_) < 5: continue
        score = float(-Bs[y, x] * np.mean(list(sn.values()) or [0]) * len(sp))
        cands.append(dict(seg=seg, score=score, ratio_lid=rl, shadow={int(f): [float(v[0] + OFF), float(v[1])] for f, v in sp.items()}, shadow_ncc=sn, caster={int(f): [float(v[0] + OFF), float(v[1])] for f, v in cp_.items()}, caster_ncc=cn_))
    keep = []
    for seg in ("temporal", "central", "nasal"):
        cs = sorted([c for c in cands if c["seg"] == seg], key=lambda c: -c["score"]); k = []
        for c in cs:
            p0 = np.array(c["shadow"][last])
            if all(np.linalg.norm(p0 - np.array(o["shadow"][last])) >= 80 for o in k): k.append(c)
            if len(k) == 2: break
        keep += k
    for i, c in enumerate(keep): c["id"] = f"B{blink}_{i}"
    sheet(blink, frames, BD, keep); return dict(blink=blink, ok=True, frames=frames, picks=keep)
def sheet(blink, frames, BD, keep):
    show = [frames[min(k, len(frames) - 1)] for k in (1, 3, 5, len(frames) - 1)]; cl = cv2.createCLAHE(3.0, (8, 8)); tiles = []; X = np.arange(1451.0)
    for f in show:
        g = cv2.cvtColor(cl.apply(np.array(M[f])), cv2.COLOR_GRAY2BGR); full = np.zeros((1080, 1920, 3), np.uint8); full[:, OFF:OFF + 1451] = g
        cv2.polylines(full, [np.c_[X + OFF, BD[f]["b"]].astype(np.int32)], False, (0, 255, 255), 1)
        for c in keep:
            if str(f) in map(str, c["shadow"]) or f in c["shadow"]:
                s = c["shadow"].get(f) or c["shadow"].get(str(f)); cv2.rectangle(full, (int(s[0]) - 55, int(s[1]) - 55), (int(s[0]) + 55, int(s[1]) + 55), (0, 0, 255), 2); cv2.putText(full, c["id"].split("_")[1] + "S", (int(s[0]) - 50, int(s[1]) + 50), 0, 0.8, (0, 0, 255), 2)
            if f in c["caster"]:
                s = c["caster"][f]; cv2.rectangle(full, (int(s[0]) - 55, int(s[1]) - 50), (int(s[0]) + 55, int(s[1]) + 50), (0, 255, 0), 2); cv2.putText(full, c["id"].split("_")[1] + "C", (int(s[0]) - 50, int(s[1]) - 30), 0, 0.8, (0, 255, 0), 2)
        for x in range(300, 1800, 100): cv2.line(full, (x, 0), (x, 12), (0, 255, 255), 2); cv2.putText(full, str(x), (x + 3, 30), 0, 0.7, (0, 255, 255), 2)
        for y in range(100, 1000, 100): cv2.line(full, (OFF, y), (OFF + 12, y), (0, 255, 255), 2); cv2.putText(full, str(y), (OFF + 15, y + 6), 0, 0.7, (0, 255, 255), 2)
        cv2.putText(full, f"f{f}", (OFF + 20, 1060), 0, 1.4, (0, 0, 255), 3); tiles.append(cv2.resize(full[0:900, OFF:OFF + 1451], None, fx=0.5, fy=0.5))
    cv2.putText(tiles[0], f"blink {blink}: red = shadow clump (nS), green = caster (nC); FULL-FRAME px", (10, 440), 0, 0.6, (255, 255, 255), 2)
    cv2.imwrite(f"{OUT}/v10_picks_blink{blink}.png", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
if __name__ == "__main__":
    res = []
    for blink, f0 in BLINKS.items():
        r = picks_for(blink, f0); res.append(r); print("blink", blink, "picks", [(c["id"], c["seg"], round(c["score"], 1), round(c["ratio_lid"], 2), len(c["shadow"])) for c in r.get("picks", [])], flush=True)
    json.dump(res, open(f"{OUT}/v10_picks.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
