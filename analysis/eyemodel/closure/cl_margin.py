"""Closed-lid MARGIN (lash line) per frame: the boundary between the bright closed-lid skin and the dark lash roots / lower lashes.
Per column x (every 4 px): image smoothed sigma 3 px; score(y) = mean(I[y-30..y-4]) - mean(I[y+4..min(y+30, H)]) (skin above,
roots below), set to 0 unless below/above mean ratio < 0.85 (a glint edge on the skin fails it); y in 560..1066.
The margin is the best CONTINUOUS path through the score (dynamic programming over columns, |dy| <= 8 px per 4-px column, cost
0.4 grey per px of dy), then smoothed (Savitzky-Golay 21 columns). Columns with path score < 4 grey are nan (margin off-frame or
not visible)."""
import numpy as np, cv2
from scipy.signal import savgol_filter
def margin(im, ylo=560, yhi=1066, step=4, maxdy=8, lam=0.4):
    H = im.shape[0]; sm = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 3)
    c = np.vstack([np.zeros((1, sm.shape[1]), np.float32), np.cumsum(sm, 0)])
    ys = np.arange(ylo, yhi); lo1, hi1 = ys - 30, ys - 4; lo2 = ys + 4; hi2 = np.minimum(ys + 30, H)
    xs = np.arange(4, im.shape[1] - 4, step)
    A = (c[hi1][:, xs] - c[lo1][:, xs]) / (hi1 - lo1)[:, None]; B = (c[hi2][:, xs] - c[lo2][:, xs]) / (hi2 - lo2)[:, None]
    S = np.where(B / np.maximum(A, 1) < 0.85, A - B, 0).T                          # (nx, ny)
    nx, ny = S.shape; acc = S[0].copy(); bp = np.zeros((nx, ny), int); d = np.arange(-maxdy, maxdy + 1)
    for i in range(1, nx):
        best = np.full(ny, -1e9); arg = np.zeros(ny, int)
        for dd in d:
            sh = np.roll(acc, dd) - lam * abs(dd)
            if dd > 0: sh[:dd] = -1e9
            elif dd < 0: sh[dd:] = -1e9
            m = sh > best; best[m] = sh[m]; arg[m] = (np.arange(ny) - dd)[m]
        acc = best + S[i]; bp[i] = arg
    path = np.zeros(nx, int); path[-1] = int(np.argmax(acc))
    for i in range(nx - 1, 0, -1): path[i - 1] = bp[i, path[i]]
    sc = S[np.arange(nx), path]; y = savgol_filter(ys[path].astype(float), 21, 2)
    scs = savgol_filter(sc, 21, 1); y[scs < 4] = np.nan
    return xs, y, None, np.c_[xs, ys[path], sc]
