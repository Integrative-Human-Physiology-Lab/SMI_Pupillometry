"""EYE-REGISTERED SHADOW MAPS over the hour. Every sample is resampled onto the f531 picture grid through its own eye pose (sclera / cornea
surface points turn with the eye), so eye-fixed texture stands still and only shadows / lashes move. Per region (nasal / temporal sclera):
  W_i    linear light, gain-normalised on the part of the region that is >= 200 px below the contact line (never lash-shadowed)
  valid  below this frame's contact line + 8 px, not saturated / sparkle (white top-hat), inside the picture
  A      eye-fixed albedo x light: per pixel the median of W over frames whose contact line is >= 230 px above the pixel, in TRAIN blocks
         (even g // 9000); falls back to the 80th percentile of the 40 highest-lid frames (flag)
  S      W / A, averaged in 1-deg bins of the lid opening a, separately for TRAIN and HELD-OUT blocks
-> data/smap_<region>.npz"""
from px_common import *
import px_lidtrack as LT
REG = dict(nasal=(820, 240, 460, 520), temporal=(0, 330, 230, 420)); ST = 2; EN_MIN = 0.35
def lin(g): return np.clip((g - 14) / 241, 1e-4, None) ** (1 / 0.45)
def main(reg):
    x0, y0, w, h = REG[reg]; x, y = np.meshgrid(np.arange(x0, x0 + w, ST), np.arange(y0, y0 + h, ST)); P, n, cor = eye_hit(rays(x, y), P531); shp = x.shape
    Pe = (P - P531.T) @ P531.R; mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "lidtrack.npz"); g = m["g"]
    use = np.where((Q["src"] >= 0) & (Q["res"] < 6) & (Z["en"] > EN_MIN) & (Z["pose"][:, 0] > -9) & (np.abs(Z["pose"][:, 1]) < 8) & (np.abs(Q["P"][:, :2]) < 8).all(1))[0]; print(reg, "usable samples", len(use), "of", len(g))
    N = len(use); Wm = np.memmap(DAT + f"_W_{reg}.dat", np.float32, "w+", shape=(N,) + shp); D = np.memmap(DAT + f"_D_{reg}.dat", np.float32, "w+", shape=(N,) + shp)
    for k, i in enumerate(use):
        ps = Pose(*Q["P"][i]); im = grey(mm, i); q = proj(Pe @ ps.R.T + ps.T).astype(np.float32); xb = LT.XS; yb = LT.curve(Z["pose"][i], ps); ok = np.isfinite(yb); yc = np.interp(q[..., 0], xb[ok], yb[ok])
        th = cv2.morphologyEx(u8(im), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)); bad = cv2.dilate(((th > 25) | (im > 235)).astype(np.uint8), np.ones((7, 7), np.uint8)); W1 = lin(cv2.GaussianBlur(cv2.remap(im, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=np.nan), (0, 0), 0.8))
        W1[cv2.remap(bad, q[..., 0], q[..., 1], cv2.INTER_NEAREST) > 0] = np.nan; d = q[..., 1] - yc; W1[(d < 8) | (q[..., 0] < 2) | (q[..., 0] > W - 3)] = np.nan; Wm[k], D[k] = W1, d
        if k % 500 == 0: print(k, N, flush=True)
    a = Z["pose"][use, 0]; tr = (g[use] // 9000) % 2 == 0; hi = tr & (a > np.percentile(a[tr], 60)); ref = np.nanmedian(Wm[np.where(hi)[0][::max(1, hi.sum() // 150)]], 0); gain = np.ones(N)
    for it in range(2):
        for k in range(N):
            m_ = (D[k] > 200) & np.isfinite(Wm[k]) & np.isfinite(ref); gain[k] = np.median(Wm[k][m_] / ref[m_]) if m_.sum() > 300 else np.nan
        A = np.full(shp, np.nan, np.float32); fb = np.zeros(shp, bool); T_ = np.where(tr & np.isfinite(gain))[0]
        for r in range(shp[0]):
            Wr = Wm[T_, r] / gain[T_, None]; far = D[T_, r] > 230; n_ = (far & np.isfinite(Wr)).sum(0)
            with np.errstate(all="ignore"): A[r] = np.where(n_ >= 25, np.nanmedian(np.where(far, Wr, np.nan), 0), np.nan); hi_ = np.argsort(-D[T_, r, shp[1] // 2])[:60]; f80 = np.nanpercentile(Wr[hi_], 80, axis=0)
            fb[r] = n_ < 25; A[r] = np.where(fb[r], f80, A[r])
        ref = A
    bins = np.arange(-8, 17); S = np.full((2, len(bins)) + shp, np.nan, np.float32); cnt = np.zeros((2, len(bins)), int)
    for s, sel in enumerate((tr, ~tr)):
        for b, lo in enumerate(bins):
            k = np.where(sel & (a >= lo - 0.5) & (a < lo + 0.5) & np.isfinite(gain))[0]; cnt[s, b] = len(k)
            if len(k) >= 5:
                k = k[np.linspace(0, len(k) - 1, min(len(k), 120)).astype(int)]; q = Wm[k] / gain[k, None, None] / A
                with np.errstate(all="ignore"): S[s, b] = np.where(np.isfinite(q).sum(0) >= max(4, 0.4 * len(k)), np.nanmedian(q, 0), np.nan)
    np.savez_compressed(DAT + f"smap_{reg}.npz", S=S, cnt=cnt, bins=bins, A=A, fallback=fb, x=x, y=y, use=use, gain=gain, a=a, train=tr); print("bins", list(zip(bins, cnt[0], cnt[1])))
    cols = []
    for b in range(len(bins)):
        if cnt[:, b].min() >= 5: cols.append(vst([text(cv2.cvtColor(cv2.resize(u8(S[s, b] * 150), None, fx=1.5, fy=1.5), cv2.COLOR_GRAY2BGR), f"{'TRAIN' if s == 0 else 'HELD'} a {bins[b]} n {cnt[s, b]}") for s in (0, 1)]))
    r = 6; cv2.imwrite(REV + f"4a_smaps_{reg}.png", vst([hst(cols[i:i + r]) for i in range(0, len(cols), r)]))
if __name__ == "__main__":
    for r in sys.argv[1:] or REG: main(r)
