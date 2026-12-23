"""Item 1 / coordinator question: which LED configuration explains the medium glint (BN f531 ~(678, 534))?
Candidate: the mirror image of the temporal-glint LED (any distance r along its fixed source ray), for a plate at yaw 45 deg
and lens-to-plate distance D (unknown: Unity 48 mm, README 30-35 mm). For each D, find r so that the virtual LED's P1 glint
lands on med at the reference pose, then predict how med - P1_T moves with gaze (slope vs limbus - P1_T), to compare with
the measured slopes (0.14 x, 0.22 y; hm02 spots.npz). Also the nasal-LED constraint (its source ray must not cross the plate)
and the lens-side (post) LED's mirror-glint position for the same D."""
import numpy as np, hm_optics as O
from scipy.optimize import brentq
cc = O.T_REF + O.COR_C; S_T = O.R.glint_point(cc, O.LED_T); u_T = (O.LED_T - S_T) / np.linalg.norm(O.LED_T - S_T)
S_N = O.R.glint_point(cc, O.LED_N); u_N = (O.LED_N - S_N) / np.linalg.norm(O.LED_N - S_N)
MED = np.array([678.3, 533.8])
def vglint(L, m, g=(0.0, 0.0), ref=650):
    x, _ = O.purkinje_px(O.reflect_pt(L, m), 1, O.T_REF, g); x = np.atleast_2d(x); return x[np.argmin(np.abs(x[:, 0] - ref))]
for D in (20, 24, 28, 32, 36, 40, 48):
    m = O.mirror(45, D)
    rs = np.arange(4, 60, 2.0); xs = np.array([vglint(S_T + r * u_T, m)[0] for r in rs])
    j = np.where(np.diff(np.sign(xs - MED[0])))[0]
    if not len(j): print("D %d: no r puts the T mirror glint on med (x range %.0f-%.0f)" % (D, xs.min(), xs.max())); continue
    r0 = brentq(lambda r: vglint(S_T + r * u_T, m)[0] - MED[0], rs[j[0]], rs[j[0] + 1]); L = S_T + r0 * u_T
    p = vglint(L, m); sl = []
    for ax, gg in ((0, ((-4, 0), (4, 0))), (1, ((0, -3), (0, 3)))):
        d = [(vglint(L, m, g, p[0]) - O.R.glint_px(g, O.T_REF, L))[ax] for g in gg]
        dl = [(O.R.limbus_px(g, O.T_REF) - O.R.glint_px(g, O.T_REF, L))[ax] for g in gg]; sl.append((d[1] - d[0]) / (dl[1] - dl[0]))
    X, sN = O.plane_hit(S_N, u_N, m); innN = O.in_plate(X[None], m)[0]
    rc = O.reflect_pt(O.C0, m); post = vglint(rc + np.array([0, 0, 15.0]), m, ref=560), vglint(rc + np.array([0, 0, -15.0]), m, ref=560)
    print("D %2d: T LED r %.1f mm from its glint at %s (z %.1f); med pred y %.1f (obs %.1f); slope x %.3f y %.3f (obs 0.14/0.22); "
          "nasal ray crosses plate at %.1f mm (inside outline: %s); real lens at %s; post-LED(+-15 mm) mirror glints %s %s"
          % (D, r0, L.round(1), L[2], p[1], MED[1], sl[0], sl[1], sN, innN, rc.round(1), post[0].round(0), post[1].round(0)))
