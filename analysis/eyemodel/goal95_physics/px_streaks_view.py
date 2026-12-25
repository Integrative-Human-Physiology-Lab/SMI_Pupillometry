"""Mean darkening (-log S) in the nice-shadow patch, per lid opening, in f531 eye-registered px (even blocks + f531), and raw f531. Saves data/streak_maps.npz."""
from px_mctest import *
z = load("nasal"); u = z["use"]; a = z["a"]; g = np.load(DAT + "hour_meta.npz")["g"][u]; ok = np.isfinite(z["gain"]) & z["train"]; x, y = z["x"], z["y"]; sl = np.s_[(y[:, 0] > 270) & (y[:, 0] < 600)]; sx = (x[0] > 900) & (x[0] < 1130); BINS = [(-7, -4), (-4, -2), (-2, -.7), (-.7, .7), (.7, 2), (2, 4), (4, 7), (7, 11)]; M_, N_, AM = [], [], []
for lo, hi in BINS:
    k = np.where(ok & (a >= lo) & (a < hi))[0]; k = k if len(k) < 60 else np.random.default_rng(0).choice(k, 60, replace=False); S = [-np.log(np.clip(z["W"][i] / z["gain"][i] / z["A"], .05, 5))[sl][:, sx] for i in k]; M_.append(np.nanmedian(S, 0) if len(k) else np.full((sl.sum(), sx.sum()), np.nan)); N_.append(len(k)); AM.append(float(np.median(a[k])) if len(k) else np.nan)
np.savez(DAT + "streak_maps.npz", M=np.array(M_), n=N_, a=AM, x=x[0][sx], y=y[:, 0][sl], bins=BINS); print(N_, AM, z["x"][0, :3])
im, _ = DA.frame(48686); x0, y0 = int(x[0][sx][0]), int(y[:, 0][sl][0]); w, h = 2 * int(sx.sum()), 2 * int(sl.sum()); raw = im[y0:y0 + h, x0:x0 + w].astype(np.float32); f = lambda v: cv2.resize(np.nan_to_num(v).astype(np.float32), (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
def ax(I, t):
    I = cv2.cvtColor(u8(I), cv2.COLOR_GRAY2BGR)
    for X in range(x0 - x0 % 50 + 50, x0 + w, 50): cv2.line(I, ((X - x0) * 4, 0), ((X - x0) * 4, 12), (0, 255, 255), 1); cv2.putText(I, str(X), ((X - x0) * 4 + 3, 24), 0, .45, (0, 255, 255), 1)
    for Y in range(y0 - y0 % 50 + 50, y0 + h, 50): cv2.line(I, (0, (Y - y0) * 4), (12, (Y - y0) * 4), (0, 255, 255), 1); cv2.putText(I, str(Y), (14, (Y - y0) * 4 + 4), 0, .45, (0, 255, 255), 1)
    return text(I, t)
lo, hi = np.percentile(raw, [1, 99]); A = ax(f((raw - lo) / (hi - lo) * 255), "RAW f531"); m = M_[3]; q = np.nan_to_num(m, nan=np.nanmedian(m)); B = ax(f(235 - 190 * np.clip(q, -.1, 1.1)), "hour mean, same lid height"); hpq = q - cv2.GaussianBlur(q.astype(np.float32), (0, 0), 7); C_ = ax(f(128 - 600 * hpq), "same, fine detail"); cv2.imwrite(REV + "9a_streaks_look.png", np.concatenate([A, B, C_], 1)); print(A.shape)
