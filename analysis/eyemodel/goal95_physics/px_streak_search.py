"""ONE search for a streak the blinded raters could judge. Pass 1: every 3rd allowed frame (even 5-minute blocks + exempt clips, not C3) whose clip (+-12) shows lid motion and whose lid is
not closed: dark straight lines on the nasal side running down-left (the lashes there run down-right), sigma 2.4-8 px, 60 px long; contrast / noise by the raters' own function.
Pass 2: lines with contrast / noise >= 2 go through the raters' own gate (rt_streaks.real: lid line, tracked frames, lid motion against the eye). The key folder is not opened."""
import sys, os, json, numpy as np, cv2, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "goal95_raters")]
from scipy.ndimage import minimum_filter1d as mi, maximum_filter1d as ma
import rt_frames as FR, rt_plant_data as PD, rt_plant_motion as PM; from rt_common import *
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/"; cv2.setNumThreads(1); STEP = int(os.environ.get("STEP", 3))
def kern(s, th, l=30):
    """s, l in half-resolution px; th = degrees from vertical, towards the left going down"""
    n = 41; y, x = np.mgrid[-n // 2 + 1:n // 2 + 1, -n // 2 + 1:n // 2 + 1].astype(float); t = np.radians(th); d = np.array([-np.sin(t), np.cos(t)]); a = x * d[0] + y * d[1]; b = x * d[1] - y * d[0]; w = np.exp(-(np.abs(a) / (l / 2)) ** 6); p = np.exp(-b ** 2 / 2 / s ** 2) - .5 * np.exp(-b ** 2 / 2 / (2 * s) ** 2); p = p - (p * w).sum() / w.sum(); k = p * w; return (-k / np.abs(k).sum()).astype(np.float32)
KS = [(s, th, kern(s, th)) for s in (1.2, 2., 3.) for th in (10, 25, 40, 55)]
def lines(im, n=4):
    q = cv2.resize(im[:, 780:1400], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32); q = np.minimum(q, 170); br = cv2.GaussianBlur(q, (0, 0), 8); R = np.stack([cv2.filter2D(q, -1, k) for _, _, k in KS]); hot = cv2.dilate((q > 160).astype(np.uint8), np.ones((25, 25))) > 0; m = R.max(0); m[(br < 50) | hot] = 0; m[:30] = m[-30:] = 0; m[:, :22] = m[:, -22:] = 0; out = []
    for _ in range(n):
        j = int(m.argmax()); y, x = np.unravel_index(j, m.shape)
        if m[y, x] <= .3: break
        s, th, _k = KS[int(R[:, y, x].argmax())]; t = np.radians(th); d = np.array([-np.sin(t), np.cos(t)]); c = np.array([x * 2 + 780.5, y * 2 + .5]); out.append((c + np.arange(-30, 31, 1.)[:, None] * d, s * 2)); m[max(y - 15, 0):y + 16, max(x - 15, 0):x + 16] = 0
    return out
def main():
    op = np.load(FR.FULL + "frames.npz")["openness"]; g = np.arange(len(op)); b = g // 9000; ok = (b % 2 == 0) | ((g > 48095) & (g < 50060)) | ((g > 62560) & (g < 63640)); ok &= ~((g > 66508) & (g < 66708)) & (op > .3) & (ma(op, 25) - mi(op, 25) > .08) & (g > 40) & (g < len(op) - 40) & (np.abs(g - FR.N0) > 14); allowed = int(ok.sum()); want = set(g[ok][::STEP].tolist()); hits, seen, t0, top = [], 0, time.time(), []
    for part in (0, 1):
        cap = cv2.VideoCapture(FR.PARTS[part]); f = 0; last = max([x - part * FR.N0 for x in want if (x >= FR.N0) == bool(part)])
        while f <= last and cap.grab():
            G = f + part * FR.N0; f += 1
            if G not in want: continue
            im = cap.retrieve()[1]; im = (im[:, :, 1] if im.ndim == 3 else im)[:, FR.OFF:FR.OFF + W].copy(); seen += 1; bc = 0
            for P, s in lines(im): c = float(PM.cn(im, P, max(9, 2.4 * s), np.random.default_rng(1))); bc = max(bc, c); (hits.append(dict(g=G, cn=c, s=s, P=P[::6].round(1).tolist())) if c >= 1.8 else None)
            top.append(bc)
            if seen % 400 == 0: print(seen, "frames", len(hits), "lines", "%.0fs" % (time.time() - t0), flush=True)
        cap.release()
    json.dump(dict(allowed=allowed, searched=seen, best_cn=np.round(top, 2).tolist(), hits=hits), open(O + "data/streak_search.json", "w")); print("allowed with motion", allowed, "searched", seen, "best c/n percentiles 50/90/99/max", np.percentile(top, [50, 90, 99, 100]).round(2), "lines >= 1.8:", len(hits), "frames", len({h["g"] for h in hits}))
def gate():
    import rt_streaks as S, contextlib, tempfile
    D = json.load(open(O + "data/streak_search.json")); h = sorted(D["hits"], key=lambda q: -q["cn"]); keep = []
    for q in h:
        if all(abs(q["g"] - k["g"]) > 5 or np.hypot(*(np.array(q["P"][5]) - k["P"][5])) > 25 for k in keep): keep.append(q)
    keep = keep[:int(os.environ.get("NMAX", 240))]; keep.sort(key=lambda q: q["g"]); print("lines", len(h), "after merging near-copies", len(keep), flush=True); res = []
    for k in range(0, len(keep), 30):
        it = [dict(id=f"X{k + j}_{q['g']}", frame=q["g"], polyline_raw=[[x + 235, y] for x, y in q["P"]]) for j, q in enumerate(keep[k:k + 30])]; fn = O + "data/_gate_tmp.json"; json.dump(dict(coordinates="raw full-frame px", items=it), open(fn, "w")); _, log = S.real(fn); res += [dict(**i, **{a: v for a, v in o.items() if a not in ("name", "frame")}) for i, o in zip(it, log)]; print(k + 30, "passed so far", sum(not r["refused"] for r in res), flush=True)
    import collections; print("reasons", collections.Counter(x for r in res for x in r["refused"]).most_common()); json.dump(res, open(O + "data/streak_gate.json", "w")); [print(r["id"], {k: r.get(k) for k in ("cn", "frames", "lid_vs_eye", "length")}) for r in res if not r["refused"]]
if __name__ == "__main__": main() if sys.argv[1] == "search" else gate()
