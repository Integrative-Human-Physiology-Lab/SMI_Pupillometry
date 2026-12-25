"""STEP 3 over the hour: does the REFRACTED iris predict where the pupil edge is seen as the eye turns? Per sample (limbus + glint pose):
raw pupil edge (upper part hidden by lid / band excluded: only points >= 40 px below the contact line), inverted to the iris plane with
n = 1.3375 or n = 1 (no refraction). A real pupil has ONE centre on the iris (it may drift slightly with size): centre = c0 + c1 (r - r0),
fitted on TRAIN blocks; held-out error = predicted - measured pupil centre, px, against gaze. Wrong optics leave an error that grows with
gaze. Also the free 'virtual depth' check (n profile)."""
from px_common import *
import px_layer as L, px_margin_hour as MH
def main():
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "margin_hour.npz"); g = m["g"]; sel = np.where((Q["src"] == 0) & (Q["res"] < 5) & np.isfinite(Z["pose"][:, 0]))[0][::2]; NS = (1.0, 1.15, 1.25, 1.3375, 1.42, 1.5); rows = []
    for i in sel:
        im = grey(mm, i); ps = Pose(*Q["P"][i]); g8 = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); dark = (g8 < 32).astype(np.uint8); nl, lab, st, cen = cv2.connectedComponentsWithStats(dark); c = proj(ps.ic[None])[0]
        if nl < 2: continue
        k = [j for j in range(1, nl) if st[j, 4] > 1200 and np.hypot(*(cen[j] * 4 - c)) < 130]
        if not k: continue
        k = max(k, key=lambda j: st[j, 4]); x0, w = st[k, 0], st[k, 2]; r0 = w * 2.0; c = np.array([(x0 + w / 2) * 4, (st[k, 1] + st[k, 3]) * 4 - r0]); t, p, ok = L.pupil_edge(im, c, r0, 120, 36)
        yc = np.interp(p[:, 0], MH.XS, MH.curve(Z["pose"][i], ps)); ok &= p[:, 1] > yc + 40
        if ok.sum() < 60: continue
        row = [g[i], Q["P"][i, 0], Q["P"][i, 1]]
        for n_ in NS:
            X = iris_hit(rays(p[ok, 0], p[ok, 1]), ps, n_)[0]; q = np.stack([(X - ps.ic) @ ps.eu, (X - ps.ic) @ ps.ev], 1); q = q[np.isfinite(q).all(1)]; use = np.ones(len(q), bool)
            for _ in range(3):
                cc, r = L.fit_circle(q[use]); e = np.linalg.norm(q - cc, axis=1) - r; use = np.abs(e) < 0.1
                if use.sum() < 40: break
            row += [*cc, r, np.sqrt((e[use] ** 2).mean()) if use.any() else np.nan]
        rows.append(row)
    R = np.array(rows); np.savez(DAT + "iris_hour.npz", R=R, NS=NS); R = R[np.isfinite(R).all(1)]; tr = (R[:, 0] // 9000) % 2 == 0; print("frames", len(R), "train", tr.sum(), "gaze x p5-95", np.percentile(R[:, 1], [5, 95]).round(1), "y", np.percentile(R[:, 2], [5, 95]).round(1))
    for j, n_ in enumerate(NS):
        c = R[:, 3 + 4 * j:5 + 4 * j]; r = R[:, 5 + 4 * j]; A = np.c_[np.ones(len(r)), r]; co = np.linalg.lstsq(A[tr], c[tr], rcond=None)[0]; e = (c - A @ co) * 57; e -= np.median(e[tr], 0); d = np.linalg.norm(e[~tr], axis=1)
        sx = [np.polyfit(R[~tr, 1 + k], e[~tr, k], 1)[0] for k in (0, 1)]; print("n %.4f held-out centre error med %.2f p90 %.2f px; slope vs gaze x %.2f y %.2f px/deg; circle residual %.2f px; radius med %.3f mm" % (n_, np.median(d), np.percentile(d, 90), *sx, np.median(R[:, 6 + 4 * j]) * 57, np.median(r)))
if __name__ == "__main__": main()
