"""Step 0c: closures and lid transitions over the whole hour, from lid geometry (cl1 border + cl1b pupil visibility).
  valid frame   : mean grey >= 40 (no-image frames ~26 are NOT closures)
  closed frame  : valid and no compact pupil visible (independent of pupil size -> constriction is not closure)
  lid-over-pupil: the pupil is truncated by the lid (bbox h < 0.9 x the pupil diameter, diameter = running 95th pct of bbox width
                  over 2 s, i.e. width stays = diameter until > half covered); lid position there = pupil bbox top (full px)
  lid speed     : |d lid position| / 15.5 px per deg (geom_bn: lid-skin sphere r 13.36 mm, 14.4-16.0 px/deg for margin elevations
                  -20..+20 deg at the centre column) -> deg/frame. Sharp: < 0.5 deg/frame (streak < 0.5*0.38*15.5 = 3 px at the
                  blur_model exposure e 0.32-0.42).
Events: closed runs (gaps <= 2 frames merged). Per event: duration, the transition frames (lid over the pupil) before and after,
their median / max speed and the lid travel covered at < 0.5 deg/frame. Writes closures.json."""
import numpy as np, json, sys
from scipy.ndimage import maximum_filter1d, percentile_filter
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
z = np.load(OUT + "closure_frames.npz"); M = z["mean"]; P = np.load(OUT + "pupil_vis.npz")["pv"]; N = len(M)
PXDEG = 15.5
valid = M >= 40; vis = P[:, 0] > 0; closed = valid & ~vis
w = P[:, 3] * 4; h = P[:, 4] * 4; top = P[:, 2] * 4
dref = percentile_filter(np.where(vis, w, 0), 95, size=61)
trunc = vis & (h < 0.9 * dref)
lidpos = np.where(trunc, top, np.nan)
spd = np.full(N, np.nan); d = np.abs(np.diff(lidpos)) / PXDEG; spd[1:] = d          # deg/frame between g-1 and g
# closed runs
ev = []; g = 0
idx = np.where(closed)[0]
runs = []
if len(idx):
    s = idx[0]; e = idx[0]
    for k in idx[1:]:
        if k - e <= 3 and valid[e:k].all(): e = k
        else: runs.append((s, e)); s = e = k
    runs.append((s, e))
def trans(a, b, step):
    """walk from frame a (first/last closed) outward while the lid is over the pupil; return frames list"""
    fr = []; k = a + step
    while 0 <= k < N and valid[k] and (trunc[k] or not vis[k]) and len(fr) < 120:
        if trunc[k]: fr.append(int(k))
        k += step
    return fr
for s, e in runs:
    dur = e - s + 1
    out = dict(start=int(s), end=int(e), frames=int(dur), seconds=round(dur / FPS, 2))
    for name, fr in (("closing", trans(s, None, -1)[::-1]), ("opening", trans(e, None, +1))):
        sp = [float(spd[k]) for k in fr[1:] if np.isfinite(spd[k]) and k - 1 in fr]
        travel = float(np.nanmax(lidpos[fr]) - np.nanmin(lidpos[fr])) / PXDEG if fr else 0.0
        slow = sum(x for x in sp if x < 0.5)
        out[name] = dict(frames=fr[:1] + fr[-1:], n=len(fr), lid_travel_over_pupil_deg=round(travel, 1),
                         speed_med=round(float(np.median(sp)), 2) if sp else None, speed_max=round(float(np.max(sp)), 2) if sp else None,
                         sharp_travel_deg=round(slow, 2))
    ev.append(out)
long = [x for x in ev if x["seconds"] > 1.0]
# lid-over-pupil epochs WITHOUT a closure (partial closures / droops), >= 0.5 s
part = []; k = 0
while k < N:
    if trunc[k]:
        s = k
        while k < N and (trunc[k] or (k + 1 < N and trunc[k + 1])): k += 1
        if k - s >= 15 and not closed[max(0, s - 2):k + 2].any():
            sp = spd[s + 1:k]; sp = sp[np.isfinite(sp)]
            part.append(dict(start=int(s), end=int(k - 1), seconds=round((k - s) / FPS, 2), lid_top_range_px=[float(np.nanmin(lidpos[s:k])), float(np.nanmax(lidpos[s:k]))],
                             cover_frac_max=round(float(1 - np.nanmin(h[s:k] / np.maximum(dref[s:k], 1))), 2), speed_med=round(float(np.median(sp)), 2) if len(sp) else None))
    k += 1
def tstr(g):
    p, l = part_local(g); s = l / FPS; return f"part{p} {l} ({int(s // 60)}:{s % 60:04.1f})"
for x in ev: x["where"] = tstr(x["start"])
for x in part: x["where"] = tstr(x["start"])
allsp = spd[np.isfinite(spd)]
res = dict(note=__doc__, n_valid=int(valid.sum()), n_invalid_dark=int((~valid).sum()), n_closed_frames=int(closed.sum()), n_closures=len(ev),
           closures_over_1s=long, partial_closures_over_0p5s=part, all_closures=ev,
           lid_over_pupil_speed_pct=dict(zip(["p10", "p50", "p90"], [round(float(v), 2) for v in np.percentile(allsp, [10, 50, 90])])))
json.dump(res, open(OUT + "closures.json", "w"), indent=1)
np.savez_compressed(OUT + "lid_over_pupil.npz", lidpos=lidpos, speed=spd, trunc=trunc, closed=closed, valid=valid, dref=dref)
print("closures", len(ev), "over 1 s", len(long), "partial epochs", len(part), "invalid frames", int((~valid).sum()))
for x in long: print(json.dumps({k: x[k] for k in ("where", "start", "end", "seconds", "closing", "opening")}))
print("--- partial")
for x in part: print(x)
