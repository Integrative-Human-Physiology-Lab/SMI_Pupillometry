"""Puzzle 7: limbus outline by template registration (soft edge). Per trial and 5-deg sector: gradient of the stored sector-mean
radial profile (fixed absolute grid R0 * RF about each frame's refined limbus centre), smoothed (sigma 2 samples); template =
median over the trial's frames; per frame the shift that maximises the normalised cross-correlation with the template within
+-20 samples (~ +-19 px) around the template edge (sub-sample parabola); valid if corr >= 0.6
and the template edge is a clear peak. Edge radius = template edge + shift. Optional robust step (robust=True; OFF by default:
it drops ~10 % of samples per sector and breaks the 80 %-of-frames common angle mask): per sector, values > 3 px from the 5-frame (1 s)
running median rejected (registration jumps; a k <= 3 per-frame fit is NOT used: the static non-circular edge leaves 3-11 px residuals
that are constant over frames and cancel in the per-trial demeaning). Returns (n, 360) radii (each sector's value on its 5 rays)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
RF = np.arange(0.82, 1.18, 0.0025)
def register(sect, R0, lag=20, half=28, cmin=0.6, robust=False, minf=10):
    S = sect.astype(float); n, ns, nr = S.shape; rr = R0 * RF
    G = np.gradient(gaussian_filter1d(np.nan_to_num(S), 2.0, axis=2), axis=2); G[~np.isfinite(S)] = np.nan
    out = np.full((n, ns), np.nan); corr = np.full((n, ns), np.nan)
    for s in range(ns):
        g = G[:, s, :]; ok = np.isfinite(g).all(1)
        if ok.sum() < minf: continue
        T = np.median(g[ok], 0); kT = int(np.argmax(T))
        if not (half + lag < kT < nr - half - lag) or T[kT] < 3 * np.median(np.abs(T)): continue
        den = T[kT - 1] - 2 * T[kT] + T[kT + 1]; rT = rr[kT] + (0.5 * (T[kT - 1] - T[kT + 1]) / den if abs(den) > 1e-9 else 0) * (rr[1] - rr[0])
        t = T[kT - half:kT + half + 1]; t = (t - t.mean()) / (t.std() + 1e-12)
        idx = np.where(ok)[0]; Wv = np.lib.stride_tricks.sliding_window_view(g[idx], 2 * half + 1, axis=1)[:, kT - half - lag:kT - half + lag + 1, :]
        Wn = (Wv - Wv.mean(-1, keepdims=True)) / (Wv.std(-1, keepdims=True) + 1e-12); c = (Wn * t).mean(-1)      # (frames, 2 lag + 1)
        j = np.argmax(c, 1); cj = c[np.arange(len(idx)), j]; good = (cj >= cmin) & (j > 0) & (j < 2 * lag)
        jj = np.clip(j, 1, 2 * lag - 1); r_ = np.arange(len(idx)); cm, cp = c[r_, jj - 1], c[r_, jj + 1]; d = cm - 2 * cj + cp
        sh = (j - lag) + np.where(np.abs(d) > 1e-9, 0.5 * (cm - cp) / np.where(np.abs(d) > 1e-9, d, 1), 0)
        out[idx[good], s] = rT + sh[good] * (rr[1] - rr[0]); corr[idx[good], s] = cj[good]
    if robust:                          # per sector: jumps > 3 px from the 5-frame (1 s) running median are rejected
        P = np.pad(out, ((2, 2), (0, 0)), mode='edge'); med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(P, 5, axis=0), -1)
        out[np.abs(out - med) > 3.0] = np.nan
    return np.repeat(out, 360 // ns, axis=1), corr
