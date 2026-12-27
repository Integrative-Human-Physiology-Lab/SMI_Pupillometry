"""lid covering the pupil: how well does the visible part give the diameter? open-lid frames (local outline), top hidden by a virtual lid (real arch, moved down). Fits: circle, ellipse, own shape (mean outline of the same eye in OTHER 5-min blocks; only shift + size free, optional k=2 change with a prior). usage: px_cover.py"""
import numpy as np, warnings; warnings.filterwarnings("ignore"); from px_ride_cross import DAT, NAME; from px_ride_diam_lib import dia, A
T = np.radians(np.arange(360) + .5); C, S = np.cos(T), np.sin(T); W2 = np.stack([np.cos(2 * T), np.sin(2 * T)], 1); FR = (.1, .25, .4, .5)
def rob(M, y, w0, P=None, it=8):
    w = w0.copy(); b = None
    for _ in range(it):
        N = M[w].T @ M[w] + (0 if P is None else P); b = np.linalg.solve(N, M[w].T @ y[w]); e = y - M @ b; w = w0 & (np.abs(e) < max(3., 2.5 * 1.4826 * np.median(np.abs(e[w0]))))
        if w.sum() < 30: return b
    return b
def ell(r, w):
    b = None; x, y = r * C, r * S; D = np.stack([x * x, x * y, y * y, x, y], 1) / np.array([1e4, 1e4, 1e4, 1e2, 1e2]); ww = w.copy()
    for _ in range(6):
        b = np.linalg.lstsq(D[ww], np.ones(ww.sum()), rcond=None)[0]; a, bb, c, d, e = b / np.array([1e4, 1e4, 1e4, 1e2, 1e2]); M = np.array([[a, bb / 2], [bb / 2, c]]); ev = np.linalg.eigvalsh(M)
        if ev[0] <= 0: return np.nan
        x0 = -np.linalg.solve(2 * M, [d, e]); k = 1 + x0 @ M @ x0; q = np.abs(np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", np.c_[x, y] - x0, M, np.c_[x, y] - x0) / k, 0)) - 1) * np.nanmean(r[w]); ww = w & (np.nan_to_num(q, nan=99) < 3)
        if ww.sum() < 40: return np.nan
    return 2 * np.sqrt(k) / (ev[0] * ev[1]) ** .25
if __name__ == "__main__":
    for r in ("port", "BN_071622L", "DBL", "LUL", "NSL"):
        z = np.load(DAT + f"ride_local_iter_{r}.npz"); V, G, B = z["nograd"], z["G"], z["B"]; o = np.flatnonzero((G > 80) & (np.isfinite(V).mean(1) > .9)); V, B = V[o], B[o]; R0 = np.array([dia(v) / 2 for v in V]); ok = np.isfinite(R0); V, B, R0 = V[ok], B[ok], R0[ok]
        H = np.array([np.linalg.lstsq(A[np.isfinite(v)], v[np.isfinite(v)], rcond=None)[0] for v in V]); k2 = H[:, 3:5] / R0[:, None]; print("== %s, %d open frames, %d blocks" % (NAME.get(r, r), len(V), len(np.unique(B))))
        for f in FR:
            E = {n: [] for n in ("circle", "ellipse", "own shape", "own shape + k2 prior")}
            for v, b, R, h in zip(V, B, R0, H):
                y0 = -R + f * 2 * R; lid = y0 + .35 * (v * C) ** 2 / (2 * R); w = np.isfinite(v) & (v * S > lid + 4)                       # below the lid arch + 4 px
                tr = B != b; tr = tr if tr.sum() >= 5 else np.ones(len(V), bool); s = np.nanmedian((V[tr] - H[tr][:, 1:3] @ np.stack([C, S])) / R0[tr][:, None], 0); s = np.where(np.isfinite(s), s, 1.); s = s / (dia(s) / 2); sd = np.maximum(k2[tr].std(0), 2e-3); y = np.nan_to_num(v)
                E["circle"].append(2 * rob(np.stack([np.ones(360), C, S], 1), y, w)[0] - 2 * R); E["ellipse"].append(ell(v, w) - 2 * R); E["own shape"].append(2 * rob(np.stack([s, C, S], 1), y, w)[0] - 2 * R); E["own shape + k2 prior"].append(2 * rob(np.stack([s, C, S, *W2.T * R], 1), y, w, np.diag(np.r_[0, 0, 0, 1 / sd ** 2 * .7 ** 2]))[0] - 2 * R)
            print("  covered %.0f %% of the height: " % (100 * f) + " | ".join("%s %+.2f, 90 %% within %.2f" % (n, np.nanmedian(e), np.nanpercentile(np.abs(e), 90)) for n, e in E.items()))
