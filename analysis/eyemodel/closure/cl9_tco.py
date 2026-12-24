"""Step 1d: initial CLOSED-reference -> OPEN-reference lid transform T_CO for closure C1 (refined later by the photometric fit).
The lash line is the same anatomical curve in both views: open = the O lid border (posterior margin on the globe, from the
checked f531 border registered into O, cl8) moved radially to the lid-skin shell r 13.36 mm (border + ~1.36 mm, fullrec's
lash-line convention); closed = the visible skin -> roots edge of the closed reference (cl_margin), which is the anterior margin.
T_CO = a rotation about the globe centre (rx about x = lid angle, ry yaw, rz roll; shells stay shells), fitted so the rotated
O lash line projects onto the closed margin curve (vertical residual at the projected column, soft-L1), grid start rx -80..-20.
usage: cl9_tco.py [C1|C3] (C3: the 9:30 closure's closed reference matched to C1's O, for the repeatability test).
Writes pose/<C>_TCO.json."""
import numpy as np, json, sys
from scipy.optimize import least_squares
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
O = np.load(OUT + "O_ref.npz"); bo = O["border"]; xs = np.arange(60, 1400, 8).astype(float)
Pb, _ = G.globe_hit(xs, bo[xs.astype(int)]); ok = np.all(np.isfinite(Pb), 1); Pb = Pb[ok]; xs = xs[ok]
PL = Pb / np.linalg.norm(Pb, axis=1, keepdims=True) * 13.36
CLN = sys.argv[1] if len(sys.argv) > 1 else "C1"   # closed set whose reference margin is matched (always to C1's O)
cp = np.load(OUT + f"pose/{CLN}_closedM.npz"); cm = cp["ref_margin"]; cx, cy = cm[:, 0], cm[:, 1]
def R3(rx, ry, rz):
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Rz @ Ry @ Rx
def res(p):
    q, _ = G.proj(PL @ R3(*p).T); yi = np.interp(q[:, 0], cx, cy, left=np.nan, right=np.nan); r = q[:, 1] - yi
    return np.where(np.isfinite(r), r, 60.0)                     # points projecting off the visible closed margin cost 60 px
best = None
for rx0 in range(-80, -19, 5):
    for rz0 in (-8, 0, 8):
        s = least_squares(res, [rx0, 0, rz0], loss="soft_l1", f_scale=5.0)
        if best is None or s.cost < best.cost: best = s
q, _ = G.proj(PL @ R3(*best.x).T); yi = np.interp(q[:, 0], cx, cy, left=np.nan, right=np.nan); r = np.abs(q[:, 1] - yi)
out = dict(note=__doc__, rot_deg=dict(rx=best.x[0], ry=best.x[1], rz=best.x[2]), n_points=int(len(PL)), n_on_margin=int(np.isfinite(r).sum()),
           resid_med_px=float(np.nanmedian(r)), resid_p90_px=float(np.nanpercentile(r, 90)),
           x_range_open=[float(xs.min()), float(xs.max())], projected_x_range=[float(q[:, 0].min()), float(q[:, 0].max())])
json.dump(out, open(OUT + f"pose/{CLN}_TCO.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))
