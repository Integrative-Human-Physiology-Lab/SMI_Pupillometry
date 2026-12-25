"""STREAKS OF THE NICE SHADOW as data. Dark ridges are traced in raw f531 (48686) in coordinates s (down along the streak direction) and t (across), by dynamic
programming from seeds = the local maxima of darkness averaged along s; each is checked in the hour mean at the same lid height, and followed over lid openings
(px_streaks_follow). -> streaks_f531.json (raw full-frame px = picture x + 235)."""
from px_common import *
import json, sys
z = np.load(DAT + "streak_maps.npz"); im, _ = DA.frame(48686); x0, y0 = int(z["x"][0]), int(z["y"][0]); DIR = unit(np.array([-.36, 1.])); NRM = np.array([DIR[1], -DIR[0]]); O_ = np.array([1035., 390.]); s_ = np.arange(-62, 66, 1.); t_ = np.arange(-75, 60, 1.); TT_, SS_ = np.meshgrid(t_, s_); GXY = O_ + SS_[..., None] * DIR + TT_[..., None] * NRM
def raw_dark():
    f = im.astype(np.float32); g = cv2.dilate(((cv2.morphologyEx(f, cv2.MORPH_TOPHAT, np.ones((13, 13))) > 16) | (f > 150)).astype(np.uint8), np.ones((5, 5))) > 0; L = -np.log(np.maximum(((f - 14).clip(.5) / 241) ** (1 / .45), 1e-4)); L[g] = np.nan; return nblur(L, 5)
def hour_dark(j): m = z["M"][j]; return m
def sample(img, xy, x0_=0, y0_=0, st=1): return cv2.remap(np.nan_to_num(img, nan=-99).astype(np.float32), ((xy[..., 0] - x0_) / st).astype(np.float32), ((xy[..., 1] - y0_) / st).astype(np.float32), cv2.INTER_LINEAR, borderValue=-99)
def clean(D): return np.where(D < -5, np.nan, D)
def fine(D, sg=9):                                             # remove the broad shade across the streaks, smooth along them
    w = np.isfinite(D).astype(np.float32); q = np.nan_to_num(D).astype(np.float32); b = lambda v, sx, sy: cv2.GaussianBlur(v, (0, 0), sigmaX=sx, sigmaY=sy); return np.where(w > 0, b(q, 1.5, 5) / np.maximum(b(w, 1.5, 5), 1e-2) - b(q, sg, 7) / np.maximum(b(w, sg, 7), 1e-2), np.nan)
def trace(F, t0, lam=.004):
    n, k = F.shape; C = np.where(np.isfinite(F), F, -.05); a = max(0, t0 - 11); b = min(k, t0 + 12); S = C[:, a:b]; V = S[0].copy(); P = []; j = np.arange(b - a); K = lam * (j[:, None] - j[None]) ** 2
    for i in range(1, n): q = V[None] - K; p = q.argmax(1); P.append(p); V = S[i] + q.max(1)
    o = [int(V.argmax())]; [o.append(int(p[o[-1]])) for p in P[::-1]]; return np.array(o[::-1]) + a
if __name__ == "__main__":
    F = fine(clean(sample(raw_dark(), GXY))); FH = fine(clean(sample(z["M"][3], GXY, x0, y0, 2))); inside = lambda p: True; pr = np.nanmean(F[25:100], 0); pk = [i for i in range(3, len(pr) - 3) if pr[i] == pr[max(0, i - 4):i + 5].max() and pr[i] > .012]; print("peaks t:", [(t_[i], round(float(pr[i]), 3), round(float(np.nanmean(FH[25:100], 0)[i]), 3)) for i in pk], "corr raw vs hour fine", round(float(np.corrcoef(F[np.isfinite(F) & np.isfinite(FH)], FH[np.isfinite(F) & np.isfinite(FH)])[0, 1]), 3)); T = []
    for i in pk: q = trace(F, i); v = F[np.arange(len(q)), q]; T.append((q, v)); print("  peak", t_[i], "contrast by s", np.round(np.nan_to_num(v[::12]), 3))
    np.savez(DAT + "streak_raw_trace.npz", q=np.array([a for a, _ in T]), v=np.array([b for _, b in T])); Z = 6; bx = (930, 300, 185, 170); f = lambda I: cv2.resize(I, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC); c = im[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]].astype(np.float32); A = cv2.cvtColor(u8(f((c - 25) / 95 * 255)), cv2.COLOR_GRAY2BGR); B = A.copy(); hm = cv2.warpAffine(np.nan_to_num(z["M"][3]).astype(np.float32), np.float32([[2, 0, x0 - bx[0]], [0, 2, y0 - bx[1]]]), (bx[2], bx[3])); Cc = cv2.cvtColor(u8(f(235 - 190 * hm)), cv2.COLOR_GRAY2BGR)
    for n, (q, v) in enumerate(T):
        p = GXY[np.arange(len(q)), q]
        for J in (B, Cc): cv2.polylines(J, [np.int32((p - bx[:2]) * Z)], False, [(0, 0, 255), (0, 200, 0), (255, 120, 0), (0, 220, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255), (180, 180, 255)][n % 8], 2); cv2.putText(J, str(int(t_[pk[n]])), tuple(int(e) for e in (p[-1] - bx[:2]) * Z), 0, .7, (255, 255, 255), 2)
    cv2.imwrite(REV + "9b_streaks_trace.png", np.concatenate([A, B, Cc], 1))
