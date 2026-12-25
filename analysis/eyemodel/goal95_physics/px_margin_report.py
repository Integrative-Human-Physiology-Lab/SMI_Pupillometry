"""Report + x4 figure of step 1 over the hour (px_margin_hour): held-out column error by lid opening, gaze, block; raw crops at spread openings."""
from px_common import *
import px_margin_hour as MH
mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "margin_hour.npz"); XS, FIT = Z["XS"], Z["FIT"]; ok = np.isfinite(Z["pose"][:, 0]) & (Q["res"] < 6); e = np.abs(Z["r"]); held = np.nanmedian(e[:, ~FIT], 1); fit = np.nanmedian(e[:, FIT], 1); a = Z["pose"][:, 0]; b = m["block"]
print("samples with a contact line:", ok.sum(), "of", len(ok)); f = lambda k: "n %4d fit %.2f held-out med %.2f p90 %.2f | all held cols p90 %.1f" % (k.sum(), np.nanmedian(fit[k]), np.nanmedian(held[k]), np.nanpercentile(held[k], 90), np.nanpercentile(e[k][:, ~FIT], 90))
for lo, hi in ((-45, -15), (-15, -10), (-10, -6), (-6, -3), (-3, 0), (0, 3), (3, 8)): k = ok & (a >= lo) & (a < hi); print("opening %4d..%3d deg" % (lo, hi), f(k) if k.sum() > 5 else k.sum())
for v in range(8): k = ok & (b == v); print("block", v, f(k))
gx, gy = Q["P"][:, 0], Q["P"][:, 1]
for nm, v, ed in (("gaze x", gx, (-20, -3, -1.5, 0, 20)), ("gaze y", gy, (-30, -1, 0, 1, 5, 40))):
    for lo, hi in zip(ed[:-1], ed[1:]): k = ok & (v >= lo) & (v < hi); print(nm, lo, hi, f(k) if k.sum() > 5 else k.sum())
rng = np.random.default_rng(1); rows = []
for lo, hi in ((-16, -12), (-10, -8), (-6, -4), (-2, -1), (3, 4.5)):
    k = np.where(ok & (a >= lo) & (a < hi) & (held < np.nanpercentile(held[ok], 90)))[0]; i = rng.choice(k); im = grey(mm, i); y = MH.curve(Z["pose"][i], Pose(*Q["P"][i])); cr = []
    for x0 in (150, 470, 800, 1030):
        y0 = int(np.nanmedian(y[(XS >= x0) & (XS < x0 + 120)])) - 40; c = crop(im, x0, y0, 120, 80); line(c, XS, y, x0, y0, 4, (0, 0, 255)); r = crop(im, x0, y0, 120, 80); cr.append(np.vstack([text(r, f"g{m['g'][i]} a {a[i]:.1f} RAW x{x0}"), c]))
    rows.append(hst(cr))
cv2.imwrite(REV + "1b_margin_hour_x4.png", vst(rows))
