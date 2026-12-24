"""Lid angular range covered by SHARP frames in closure C1 (7:21-7:49), in the lid frame of the open reference O.
Angle of a frame = its lid rotation about the globe's horizontal axis relative to O:
  open-state frames  : cl6 open pose dphi (relative to O = frame 63520);
  closed-state frames: T_CO rx (cl9, closed reference -> O, -49..-50 deg for every yaw tried) + cl7 closed dphi.
Sharp = |angle change| to both neighbours < 0.5 deg/frame (streak < 3 px at e 0.38) and pose residual < 3 px.
Writes coverage_C1.json."""
import numpy as np, json, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
T = json.load(open(OUT + "pose/C1_TCO.json")); rx = T["rot_deg"]["rx"]
c = np.load(OUT + "pose/C1_closedM.npz"); o = np.load(OUT + "pose/C1_open.npz")
fr = np.r_[c["frames"], o["frames"]]; ang = np.r_[rx + c["pose"][:, 0], o["pose"][:, 0]]; res = np.r_[c["resid"], o["resid"]]
k = np.argsort(fr); fr, ang, res = fr[k], ang[k], res[k]
_, u = np.unique(fr, return_index=True); fr, ang, res = fr[u], ang[u], res[u]
d = np.abs(np.diff(ang)); sp = np.full(len(ang), np.nan); sp[1:-1] = np.fmax(d[:-1], d[1:])
sharp = (sp < 0.5) & (res < 3)
def rng(m): return [round(float(np.nanmin(ang[m])), 1), round(float(np.nanmax(ang[m])), 1)] if m.any() else None
closed = fr < 63446; opening = (fr >= 63446) & (fr < 63470); openst = fr >= 63470
out = dict(note=__doc__, T_CO_rx_deg=rx,
           closed_state=dict(n=int(closed.sum()), n_sharp=int((closed & sharp).sum()), sharp_range_deg=rng(closed & sharp), p5_p95_sharp=[round(float(v), 1) for v in np.nanpercentile(ang[closed & sharp], [5, 95])]),
           opening_63446_63470=dict(n=int(opening.sum()), n_sharp=int((opening & sharp).sum()), sharp_range_deg=rng(opening & sharp), all_range_deg=rng(opening),
                                    speeds_deg_per_frame=[round(float(v), 2) if np.isfinite(v) else None for v in sp[opening]]),
           open_state=dict(n=int(openst.sum()), n_sharp=int((openst & sharp).sum()), sharp_range_deg=rng(openst & sharp)))
gap_lo = out["closed_state"]["sharp_range_deg"][1]; hi = [r for r in (out["opening_63446_63470"]["sharp_range_deg"], out["open_state"]["sharp_range_deg"]) if r]
out["unsampled_gap_deg"] = [round(gap_lo, 1), round(min(h[0] for h in hi), 1)]
json.dump(out, open(OUT + "coverage_C1.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))
