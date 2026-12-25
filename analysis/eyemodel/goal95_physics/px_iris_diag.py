"""Why did every n leave a slope of the pupil-centre error with gaze (1.4 / -2.3 px per deg)? Candidates: (a) limbus v6 centre jitter enters the
gaze (gaze from the limbus - glint offset: 1 px of limbus error = 0.22 deg and moves the predicted pupil by ~1 px); (b) the visual / optical axis
convention (gaze 0 offset); (c) real pupil-centre drift. Test: gaze solved from the glints ONLY (T held), so limbus noise cannot enter."""
from px_common import *
import px_pose as PP
z = np.load(DAT + "iris_hour.npz"); R = z["R"]; NS = z["NS"]; R = R[np.isfinite(R).all(1)]; mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); ix = {int(g): i for i, g in enumerate(m["g"])}; I = np.array([ix[int(g)] for g in R[:, 0]]); g = m["g"][I]; P = Q["P"][I]; G = Q["G"][I]
o = np.argsort(g); T0 = np.zeros((len(I), 2))
for k in (0, 1): s = P[o, 2 + k]; T0[o, k] = np.array([np.median(s[max(0, j - 40):j + 41]) for j in range(len(s))])
P1, r1 = PP.solve(np.zeros((len(I), 2)), G[:, :2], G[:, 2:], np.zeros(len(I)), T0, np.full(len(I), 200.0)); print("glint-only pose: glint residual px", np.median(np.abs(r1[:, 2:6])).round(2), "| gaze difference to limbus + glints: sd x %.2f y %.2f deg" % tuple((P1[:, :2] - P[:, :2]).std(0)))
tr = (g // 9000) % 2 == 0
def centre_px(j, Pz):                                    # measured pupil centre as a picture point: invert back with the pose it was made with
    out = np.zeros((len(I), 2)); 
    for k in range(len(I)): ps = Pose(*P[k]); X = ps.ic + R[k, 3 + 4 * j] * ps.eu + R[k, 4 + 4 * j] * ps.ev; out[k] = iris_to_px(X[None], ps, NS[j])[0]
    return out
meas = centre_px(3, P)
for nm, Pz in (("limbus + glints", P), ("glints only", P1)):
    for j, n_ in enumerate(NS):
        c = np.zeros((len(I), 2))
        for k in range(len(I)):
            ps = Pose(*Pz[k]); X = iris_hit(rays(*meas[k][:, None]), ps, n_)[0][0]; c[k] = [(X - ps.ic) @ ps.eu, (X - ps.ic) @ ps.ev]
        A = np.c_[np.ones(len(I)), R[:, 5 + 4 * j]]; ok = np.isfinite(c).all(1); co = np.linalg.lstsq(A[tr & ok], c[tr & ok], rcond=None)[0]; e = (c - A @ co) * 57; h = ~tr & ok; d = np.linalg.norm(e[h] - np.median(e[h], 0), axis=1); print(nm, "n %.3f held med %.2f p90 %.2f px | robust sd %.2f / %.2f | slope x %.2f y %.2f px/deg" % (n_, np.median(d), np.percentile(d, 90), *(1.48 * np.median(np.abs(e[h] - np.median(e[h], 0)), 0)), *[np.polyfit(Pz[h, k], e[h, k], 1)[0] for k in (0, 1)]))
