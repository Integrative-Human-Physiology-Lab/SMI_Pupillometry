"""INJECTION: independent check of the warp operator (no pipeline, no compression).
On real frames of the sensitivity window, each mode is applied and the ACTUAL radial displacement of the image is measured
along rays from the warp centre: per angle, the injected radial intensity profile I_inj(r) (r in Rh +- 12 px, step 0.1)
is matched to the original I(r - s); s = argmin SSD (sub-pixel, s in -4..4). Angles where pixels were restored
(glint, lid, lash) are reported separately. Expected s = delta(theta).
Also writes the 'pixels changed' maps (which pixels the warp touched) for the picture check.
usage: python inj_check_operator.py <sub> <eye> <outdir>"""
import sys, os, json, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import inj_warp, inj_run
sub, eye, outd = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(outd, exist_ok=True)
G = inj_run.load_geometry(sub, eye); g = G["L Pupil"]; b = g['block']
M = json.load(open(os.path.join(inj_run.MAN, sub + ".json"))); R = [r for r in M['recordings'] if r['eye'] == eye and r['blocks']][0]; fps = R['fps']
on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
ok = np.where(np.isfinite(g['cx']) & np.isfinite(g['Rh'][:, 0]) & (g['x'] < on - 5) & (g['x'] > on - 15))[0][::6][:6]

def bil(Y, X, Yy):
    return cv2.remap(Y.astype(np.float32), X.astype(np.float32), Yy.astype(np.float32), cv2.INTER_LINEAR)
rows = []
MODES = [("sec0", 2), ("sec0", 0.5), ("sec0", 0.1), ("sec270", 2), ("sec90", 1), ("cos2", 1), ("scale", 1), ("trans0", 1), ("trans90", 0.5)]
for k in ok:
    xq = g['x'][k]; t = b['label_frame'] / fps + (xq - b['label_s'])
    part = [p for p in R['parts'] if p['first_frame'] / fps <= t < (p['first_frame'] + p['frames']) / fps][0]
    f = os.path.join(inj_run.RAW, sub, part['file'])
    buf = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.6f" % (t - part['first_frame'] / fps), "-i", f, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True).stdout
    Y = np.frombuffer(buf[:1920 * 1080], np.uint8).reshape(1080, 1920)
    cx, cy, Rh, bd = inj_run.geom_at(g, xq)
    th = np.radians(np.arange(360.0)); rr = np.arange(-12, 12.01, 0.1)
    X = cx + (Rh[:, None] + rr[None]) * np.cos(th)[:, None]; Yy = cy + (Rh[:, None] + rr[None]) * np.sin(th)[:, None]
    P0 = bil(Y, X, Yy)
    for mode, A in MODES:
        Yw, info = inj_warp.warp_Y(Y, cx, cy, Rh, mode, A, bd)
        P1 = bil(Yw, X, Yy); changed = (Yw != Y)
        if mode.startswith("trans"):
            phi = np.radians(float(mode[5:])); exp = A * np.cos(th - phi)
        else: exp = inj_warp.delta_profile(mode, A, Rh)
        shifts = np.arange(-40, 41)  # in 0.1 px
        meas = np.full(360, np.nan)
        for a in range(360):
            p0, p1 = P0[a], P1[a]
            if np.ptp(p0) < 15: continue      # no edge on this ray (lid / glint / lash): skip
            best = None
            for s in shifts:   # I_inj(r) = I(r - s)  <=> p1[i] = p0[i - s]
                if s >= 0: e = np.mean((p1[40 + s:-40] - p0[40:-40 - s]) ** 2) if s > 0 else np.mean((p1[40:-40] - p0[40:-40]) ** 2)
                else: e = np.mean((p1[40 + s:-40 + s] - p0[40:-40]) ** 2)
                if best is None or e < best[0]: best = (e, s)
            meas[a] = best[1] / 10.0
        # was any pixel near the ray's edge point restored (kept original) although the field is non-zero there?
        ex = np.clip(np.round(cx + Rh * np.cos(th)).astype(int), 0, 1919); ey = np.clip(np.round(cy + Rh * np.sin(th)).astype(int), 0, 1079)
        touched = changed[ey, ex] | (np.abs(exp) < 0.05)
        err = meas - exp; m = touched & np.isfinite(meas)
        rows.append((k, mode, A, np.nanmean(err[m]), np.nanstd(err[m]), np.nanmax(np.abs(err[m])) if m.any() else np.nan, m.sum(), (~touched & np.isfinite(meas)).sum(),
                     np.nanmean(meas[~touched & (np.abs(exp) >= 0.05)]) if (~touched & (np.abs(exp) >= 0.05) & np.isfinite(meas)).any() else np.nan))
    if k == ok[0]:
        Yw, info = inj_warp.warp_Y(Y, cx, cy, Rh, "sec0", 2, bd); np.save(os.path.join(outd, "frame_%s_%s.npy" % (sub, eye)), np.stack([Y, Yw]))
        json.dump(dict(cx=float(cx), cy=float(cy), Rh=[float(v) for v in Rh], border=None if bd is None else [float(v) for v in bd], x=float(xq)),
                  open(os.path.join(outd, "frame_%s_%s.json" % (sub, eye)), "w"))
with open(os.path.join(outd, "operator_%s_%s.txt" % (sub, eye)), "w") as fh:
    fh.write("frame mode A | measured - expected displacement at warped edge points: mean sd max|err| n_angles | n restored/untouched angles | mean measured shift at restored angles\n")
    for r in rows: fh.write("%d %-8s %4.2f | %+.3f %.3f %.3f %d | %d | %s\n" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], "%+.2f" % r[8] if np.isfinite(r[8]) else "-"))
    import collections; S = collections.defaultdict(list)
    for r in rows: S[(r[1], r[2])].append(r[3:6])
    fh.write("\nsummary over frames (mode A: mean err, mean sd, max |err|)\n")
    for key, v in S.items(): v = np.array(v); fh.write("%-8s %4.2f  %+.3f  %.3f  %.3f\n" % (key[0], key[1], np.nanmean(v[:, 0]), np.nanmean(v[:, 1]), np.nanmax(v[:, 2])))
print(open(os.path.join(outd, "operator_%s_%s.txt" % (sub, eye))).read()[-900:])
