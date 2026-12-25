"""EDGES of the nice shadow, per hour sample. In S (sample / eye albedo, f531 eye-registered px): the patch = a dark corner bounded by two straight
soft edges, S = base (1 - D q1 q2), q = erf step (sigma) of the signed distance to each edge -> corner, edge angles, edge sigmas, darkness, by
least squares from several starts. LOCAL lid motion: the lash-root band right above (raw goggle px, x 880-1180) registered to f531 by high-passed NCC,
chained through keyframes sorted by lid opening. -> data/edges.npz"""
from px_common import *
import px_mctest as MT, px_lidtrack as LT
from scipy.optimize import least_squares
from scipy.special import erf
z = MT.load("nasal"); P0 = np.load(DAT + "pose_c0.npz")["P"]; a = P0[:, 0]; mm, m = hour(); Q = np.load(DAT + "hour_pose.npz")["P"]; u = z["use"]; x0, y0 = z["x"][0, 0], z["y"][0, 0]
def band(j):
    im = grey(mm, u[j]); im = cv2.GaussianBlur(np.minimum(im, 150), (0, 0), 1.5); return im - cv2.GaussianBlur(im, (0, 0), 14)
def contact(j): y = LT.curve(P0[j], Pose(*Q[u[j]])); return y
def fit(S, guess):
    X, Y = np.meshgrid(np.arange(S.shape[1]) * 2.0 + x0, np.arange(S.shape[0]) * 2.0 + y0); best = None
    for gx, gy in guess:
        w = (np.abs(X - gx) < 75) & (Y > gy - 85) & (Y < gy + 45) & np.isfinite(S)
        if w.sum() < 1500: continue
        xx, yy, s = X[w], Y[w], np.clip(S[w], 0, 1.5)
        def mod(p):
            n1 = np.array([np.sin(p[2]), -np.cos(p[2])]); n2 = np.array([-np.sin(p[3]), -np.cos(p[3])]); d1 = (xx - p[0]) * n1[0] + (yy - p[1]) * n1[1]; d2 = (xx - p[0]) * n2[0] + (yy - p[1]) * n2[1]; q = lambda d, sg: .5 * (1 + erf(d / (1.414 * np.clip(np.abs(sg), 1, 40)))); return p[7] * (1 - p[6] * q(d1, p[4]) * q(d2, p[5]))
        o = least_squares(lambda p: mod(p) - s, [gx, gy, .6, .75, 6, 6, .4, .95], loss="soft_l1", f_scale=.05, max_nfev=60, x_scale=[10, 10, .2, .2, 3, 3, .1, .1]); r = 1 - np.var(mod(o.x) - s) / np.var(s)
        if best is None or r > best[1]: best = (o.x, r)
    return best
def main(n=420):
    rng = np.random.default_rng(0); ok = np.isfinite(z["gain"]) & (np.abs(P0[:, 1]) < 4.5); pick = []
    for tr in (True, False):
        for lo in np.arange(-7.5, 12.6, 1.0): k = np.where(ok & (z["train"] == tr) & (a >= lo) & (a < lo + 1))[0]; pick += list(rng.choice(k, min(len(k), n // 40), replace=False))
    pick = np.array(pick); j0 = int(np.argmin(np.abs(m["g"][u] - 48684))); ref = band(j0); y0c = contact(j0); keys = [(a[j0], j0, ref, np.zeros(2))]; X0, X1 = 880, 1180; order = pick[np.argsort(np.abs(a[pick] - a[j0]))]; loc = {}
    yc0 = lambda y, x: np.interp(x, LT.XS[np.isfinite(y)], y[np.isfinite(y)])
    for j in order:
        b = band(j); yj = contact(j); cand = sorted(keys, key=lambda k: abs(k[0] - a[j]))[:4] + ([keys[0]] if abs(a[j] - a[j0]) < 6 else []); res = []
        for ka, kj, kb, kd in cand:
            yk = yc0(contact(kj), 1030); y1 = int(yk) - 92; y2 = int(yk) - 6; dy0 = yc0(yj, 1030) - yk
            if y1 < 2: continue
            T_ = kb[y1:y2, X0:X1]; sy1, sy2 = int(max(0, y1 + dy0 - 45)), int(min(H, y2 + dy0 + 45)); R_ = b[sy1:sy2, X0 - 35:X1 + 35]
            if R_.shape[0] <= T_.shape[0]: continue
            c = cv2.matchTemplate(R_, T_, cv2.TM_CCOEFF_NORMED); _, v, _, p = cv2.minMaxLoc(c); res.append((v, kd + [p[0] - 35, p[1] + sy1 - y1]))
        if not res: continue
        v, d = max(res, key=lambda r: r[0]); loc[j] = (v, *d)
        if v > .55 and min(abs(k[0] - a[j]) for k in keys) > .35: keys.append((a[j], j, b, np.array(d, float)))
    out = []
    for j in pick:
        if j not in loc: continue
        S = nblur(z["W"][j]) / z["gain"][j] / z["A"]; yj = 385 + (loc[j][2] if loc[j][0] > .45 else (yc0(contact(j), 1030) - yc0(y0c, 1030))); y_g = 440 + .75 * (yj - 385); f = fit(S, [(1030, y_g), (1015, y_g + 22), (1040, y_g - 22), (1020, y_g + 45)]); 
        if f: out.append([j, a[j], z["train"][j], *loc[j], *f[0], f[1], *P0[j][:2], *Q[u[j]]])
    R = np.array(out, float); np.savez(DAT + "edges.npz", R=R, cols="sample a train ncc dx dy cx cy th1 th2 sg1 sg2 D base r2 pa pb gx gy tx ty".split()); g = (R[:, 14] > .75) & (R[:, 3] > .5); print("samples", len(R), "good", g.sum(), "keys", len(keys))
    for lo in np.arange(-7, 13, 2.0):
        k = g & (R[:, 1] >= lo) & (R[:, 1] < lo + 2)
        if k.sum() > 3: print("a %4.0f n %3d | lid dx %5.1f dy %6.1f | corner x %6.1f y %6.1f (sd %.1f %.1f) | angles %4.0f %4.0f | sigma px %.1f %.1f | darkness %.2f | r2 %.2f" % (lo + 1, k.sum(), *np.median(R[k][:, [4, 5, 6, 7]], 0), *(1.48 * np.median(np.abs(R[k][:, 6:8] - np.median(R[k][:, 6:8], 0)), 0)), *np.degrees(np.median(R[k][:, 8:10], 0)), *np.median(np.abs(R[k][:, 10:12]), 0), np.median(R[k][:, 12]), np.median(R[k][:, 14])))
if __name__ == "__main__": main()
