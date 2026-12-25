"""Lid contact line over the hour, v2 (v1 = px_margin_hour locked onto the pupil edge; its held-out column score did not notice, the x4
figure did). Curve = the f531 contact line (smooth degree-6 fit) lifted to 3D, lid opening a (deg) + roll b, re-seated on the eye. Cues:
  edge       bright above -> darker below at sigma 3, along the curve; every gradient within 11 px of the fitted pupil CIRCLE removed
  meniscus   thin bright highlight on the curve (top-hat)
  texture    lashes / sparkle (thin dark or bright structure) in the 12-56 px above the curve, a smooth eye in the 12-56 px below
  pupil      no visible-pupil pixel may lie above the curve (penalty per column)
Per sample the energy over a x b; the path over time by Viterbi (|delta a| cost, reset over gaps); then a local refinement (a, b, c)."""
from px_common import *
import px_margin as PM, time
c531 = np.load(DAT + "contact531.npz"); XS = np.arange(60, 1221, 8); _k = np.polyfit((c531["x"] - 640) / 600, c531["y"], 6, w=np.clip(c531["e"], 0.3, 4)); Y0 = np.polyval(_k, (XS - 640) / 600); B0 = eye_hit(rays(XS, Y0), P531)[0]
def curve(p, ps):
    P = rot_lid(B0, p[0], P531.T) - P531.T; b, y = np.radians(p[1]), np.radians(p[2]); P = P @ np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]]); P = P @ np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    d = unit(P); o = np.broadcast_to(ps.T, d.shape); tc = sph(o, d, ps.cc, COR_R)[1]; r = np.fmax(SCL_R, np.where((d @ ps.axis) > 0.86, np.nan_to_num(tc), 0)); q = proj(ps.T + d * r[:, None]); y = np.interp(XS, *q[np.argsort(q[:, 0])].T, left=np.nan, right=np.nan); k = np.isfinite(y)
    if k.sum() > 60: y = np.where(k, np.polyval(np.polyfit((XS[k] - 640) / 600, y[k], 7), (XS - 640) / 600), np.nan)
    return y
def pupil(im, ps):
    g8 = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); n, lab, st, cen = cv2.connectedComponentsWithStats((g8 < 30).astype(np.uint8)); c = proj(ps.ic[None])[0]; k = [j for j in range(1, n) if st[j, 4] > 500 and np.hypot(*(cen[j] * 4 - c)) < 200]
    if not k: return None, None
    k = max(k, key=lambda j: st[j, 4]); m = lab == k; top = np.where(m.any(0), m.argmax(0) * 4.0, np.nan); bot = np.where(m.any(0), (m.shape[0] - 1 - m[::-1].argmax(0)) * 4.0 + 4, np.nan); x = np.arange(m.shape[1]) * 4.0 + 2; ok = np.isfinite(bot); q = np.c_[x[ok], bot[ok]]
    s = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]; cc = s[:2]; r = np.sqrt(max(s[2] + cc @ cc, 1)); return (cc, r), np.interp(XS, x, top, left=np.nan, right=np.nan)
AG = np.arange(-24, 18.1, 0.5); BG_ = np.array([-4, -2, 0, 2, 4.0])
def fields(im, ps):
    g = cv2.GaussianBlur(im, (0, 0), 3.0); gy = (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / 2; pu, top = pupil(im, ps); e = np.clip(-gy, -0.7, 2.0)
    if pu is not None:
        yy, xx = np.mgrid[0:H, 0:W]; e[np.abs(np.hypot(xx - pu[0][0], yy - pu[0][1]) - pu[1]) < 11] = 0
    th = cv2.morphologyEx(u8(cv2.GaussianBlur(im, (0, 0), 1.0)), cv2.MORPH_TOPHAT, np.ones((21, 1), np.uint8)).astype(np.float32); hl = np.roll(cv2.blur(np.clip(th / 40, 0, 2), (5, 9)), 4, 0)
    bh = cv2.morphologyEx(u8(cv2.GaussianBlur(im, (0, 0), 1.5)), cv2.MORPH_BLACKHAT, np.ones((1, 19), np.uint8)).astype(np.float32); tx = cv2.blur(np.clip(bh / 8, 0, 1) + np.clip(th / 25, 0, 1), (31, 45)); return e, hl + 1.2 * np.roll(tx, 34, 0) - 3.5 * np.roll(tx, -36, 0), top
def energy(e, hl, top, y):
    k = np.isfinite(y) & (y > 6) & (y < H - 8)
    if k.sum() < 90: return -9.0
    yi = y[k].round().astype(int); s = e[yi, XS[k]].sum() + 0.6 * hl[yi, XS[k]].sum(); pen = np.nansum(np.clip(y[k] - 6 - top[k], 0, 40)) * 0.15 if top is not None else 0; return (s - pen) / len(XS)
def refine(ps, p, e, hl, top):
    best = (energy(e, hl, top, curve(p, ps)), tuple(p))
    for sa, sb, sc in ((0.25, 1, 2), (0.12, 0.5, 1), (0.06, 0.25, 0.5)):
        for _ in range(4):
            n = max((energy(e, hl, top, curve(q, ps)), q) for q in [(best[1][0] + i * sa, best[1][1] + j * sb, best[1][2] + k * sc) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
            if n[0] <= best[0] + 1e-9: break
            best = n
    return best
def main():
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); sel = np.where((Q["src"] >= 0) & (Q["res"] < 6) & (np.abs(Q["P"][:, 1]) < 12))[0]; E = np.full((len(sel), len(AG)), -9.0); Bb = np.zeros((len(sel), len(AG)), int); t0 = time.time()
    for k, i in enumerate(sel):
        ps = Pose(*Q["P"][i]); f = fields(grey(mm, i), ps); q = np.array([[energy(*f, curve((a, b, 0), ps)) for b in BG_] for a in AG]); q -= 0.02 * np.abs(BG_)[None]; E[k] = q.max(1); Bb[k] = q.argmax(1)
        if k % 300 == 0: print(k, len(sel), "%.0fs" % (time.time() - t0), flush=True)
    g = m["g"][sel]; C = E[0].copy(); BK = np.zeros(E.shape, int); D = np.abs(AG[:, None] - AG[None])
    for k in range(1, len(sel)):
        w = 0.08 * np.exp(-(g[k] - g[k - 1] - 12) / 120); T = C[None] - np.minimum(w * D, 0.35); BK[k] = T.argmax(1); C = T.max(1) + E[k]
    j = int(C.argmax()); path = np.zeros(len(sel), int)
    for k in range(len(sel) - 1, -1, -1): path[k] = j; j = BK[k][j]
    n = len(m["g"]); pose = np.full((n, 3), np.nan); en = np.full(n, np.nan); mg = np.full(n, np.nan)
    for k, i in enumerate(sel):
        ps = Pose(*Q["P"][i]); f = fields(grey(mm, i), ps); s, p = refine(ps, (AG[path[k]], BG_[Bb[k, path[k]]], 0.0), *f); pose[i], en[i] = p, s; mg[i] = s - E[k][np.abs(AG - p[0]) > 3].max()
    np.savez(DAT + "lidtrack.npz", pose=pose, en=en, margin=mg, E=E, sel=sel, AG=AG); print("done %.0fs" % (time.time() - t0))
def draw(im, p, ps, lab, f=.33, th=3):
    a = cv2.cvtColor(u8((im - 10) * 1.6), cv2.COLOR_GRAY2BGR); line(a, XS, curve(p, ps), 0, 0, 1, (0, 0, 255), th); return text(cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)[:int(740 * f)], lab)
def sheet(name="1c_lidtrack_sheet.png", n=24, sel=None):
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "lidtrack.npz"); ok = np.where(np.isfinite(Z["pose"][:, 0]))[0]; ok = ok[np.argsort(Z["pose"][ok, 0])]; pick = ok[np.linspace(0, len(ok) - 1, n).astype(int)] if sel is None else sel
    out = [draw(grey(mm, i), Z["pose"][i], Pose(*Q["P"][i]), f"g{m['g'][i]} a {Z['pose'][i,0]:.1f} b {Z['pose'][i,1]:.1f} e {Z['en'][i]:.2f} m {Z['margin'][i]:.2f}") for i in pick]; cv2.imwrite(REV + name, vst([hst(out[i:i + 4]) for i in range(0, len(out), 4)]))
def smoke():
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); out = []; t0 = time.time()
    for g in (48684, 41148, 41556, 57012, 67608, 16980, 26900, 33511, 36477, 56647, 40604, 20878):
        i = int(np.argmin(np.abs(m["g"] - g)))
        if Q["src"][i] < 0: continue
        ps = Pose(*Q["P"][i]); im = grey(mm, i); f = fields(im, ps); q = np.array([[energy(*f, curve((a, b, 0), ps)) for b in BG_] for a in AG]); ia, ib = np.unravel_index(q.argmax(), q.shape); s, p = refine(ps, (AG[ia], BG_[ib], 0.0), *f); out.append(draw(im, p, ps, f"g{m['g'][i]} a {p[0]:.1f} b {p[1]:.1f} c {p[2]:.1f} e {s:.2f} gaze {Q['P'][i,0]:.1f} {Q['P'][i,1]:.1f}", .45))
    print("%.1fs" % (time.time() - t0)); cv2.imwrite(REV + "1c_smoke.png", vst([hst(out[i:i + 3]) for i in range(0, len(out), 3)]))
if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]: smoke()
    elif sys.argv[1:] == ["sheet"]: sheet()
    else: main(); sheet()
