"""Step 0d: lid angle per frame and the lid angular range covered by SHARP frames around every closure > 1 s.
Lid elevation phi from the cl1 border row (median of the 3 central strips, q4 x 180..270) through geom_bn: the image row of a
point on the lid-skin sphere (r 13.36 mm) at the centre column vs its elevation (tabulated -45..+40 deg, monotone).
NOTE the q4 border is the first sustained darkening from the top: the upper edge of the lash band when open, the lash line when
closed. It is a lid-borne position but not the same anatomical point in both states (bias a few deg); cl5 tracks lid-borne
features at full resolution for the closures used.
speed(g) = max(|phi(g) - phi(g-1)|, |phi(g+1) - phi(g)|) deg/frame. Sharp: speed < 0.5 (streak < 3 px at e 0.38).
Writes lid_speed.json and lid_phi.npy."""
import numpy as np, json, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
ph = np.linspace(-45, 40, 341); a = np.radians(ph)
P = np.stack([np.zeros_like(a), 13.36 * np.sin(a), -13.36 * np.cos(a)], -1); yrow = G.proj(P)[0][:, 1]   # decreasing with phi
z = np.load(OUT + "closure_frames.npz"); y = np.median(z["border_strips_q4"][:, 2:5], 1) * 4
phi = np.interp(y, yrow[::-1], ph[::-1]); phi[z["mean"] < 40] = np.nan
d = np.abs(np.diff(phi)); sp = np.full(len(phi), np.nan); sp[1:-1] = np.fmax(d[:-1], d[1:])
np.save(OUT + "lid_phi.npy", phi)
J = json.load(open(OUT + "closures.json")); res = []
for e in J["closures_over_1s"]:
    s, t = e["start"], e["end"]; seg = np.arange(s - 60, t + 61)
    if np.isnan(phi[seg]).mean() > 0.3: continue
    # the transitions: frames whose lid lies between the open and the closed level
    p = phi[seg]; v = sp[seg]; op = np.nanpercentile(phi[s - 60:s - 20], 50); cl = np.nanmedian(phi[s:t + 1])
    out = dict(where=e["where"], start=s, end=t, seconds=e["seconds"], phi_open_before=round(float(op), 1), phi_closed=round(float(cl), 1),
               phi_open_after=round(float(np.nanmedian(phi[t + 20:t + 60])), 1))
    for thr in (0.25, 0.5, 1.0):
        sh = np.isfinite(v) & (v < thr); bins = np.unique(np.floor(p[sh]))
        out[f"sharp<{thr}"] = dict(n_frames=int(sh.sum()), deg_bins_covered=int(len(bins)), range=[round(float(np.nanmin(p[sh])), 1), round(float(np.nanmax(p[sh])), 1)] if sh.any() else None)
    tr = (p < op - 3) & (p > cl + 3)
    out["transition_frames_between"] = int(tr.sum()); out["transition_speed_med"] = round(float(np.nanmedian(v[tr])), 2) if tr.any() else None
    res.append(out)
json.dump(dict(note=__doc__, closures=res), open(OUT + "lid_speed.json", "w"), indent=1)
for r in res: print(r["where"], r["seconds"], "open %.1f closed %.1f" % (r["phi_open_before"], r["phi_closed"]), "| sharp<0.5:", r["sharp<0.5"], "| trans n", r["transition_frames_between"], "spd", r["transition_speed_med"])
