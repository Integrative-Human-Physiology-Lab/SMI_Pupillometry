"""Lateral-arc limbus fit, the same measure on a real BN frame and a model render (2026-12-22, step 1): rays from the
pupil-blob centre at angles within +-35 deg of horizontal (both sides; lids do not cover them), the limbus point = the largest
outward brightening (iris -> sclera, smoothed profile) in r 300-540 px; a circle (cx, cy, R) least-squares through all points
(algebraic fit). Also reports per side (image-left / image-right) the mean limbus radius from the pupil centre, and the
limbal dip (min grey between the pupil edge + 60 px and the limbus point) vs the iris plateau (median grey 20-60 px outside
the pupil edge). usage: limbus_arcs.py real_npz render_png [out.png]"""
import sys, numpy as np, cv2, json
z = np.load(sys.argv[1], allow_pickle=False); gr = z["gray"].astype(np.float32)
im = cv2.imread(sys.argv[2], 0); gm = cv2.flip(cv2.resize(im, (1451, 1080), interpolation=cv2.INTER_AREA) if im.shape[1] != 1451 else im, 1).astype(np.float32)
def blob(a):
    b = (cv2.GaussianBlur(a.astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(b); k = 1 + np.argmax(st[1:, 4]); return cen[k], np.sqrt(st[k, 4] / np.pi)
def fit(g, nm):
    (cx, cy), rp = blob(g); rr = np.arange(150, 560, 0.5); P = []; side = {"left": [], "right": []}; dips = []; plat = []
    for adeg in np.r_[np.arange(-35, 36, 2), np.arange(145, 216, 2)]:
        a = np.radians(adeg); X = cx + rr * np.cos(a); Y = cy - rr * np.sin(a); ok = (X > 1) & (Y > 1) & (X < g.shape[1] - 2) & (Y < g.shape[0] - 2)
        if ok.sum() < len(rr) * 0.9: continue
        v = cv2.remap(g, X[ok].astype(np.float32).reshape(1, -1), Y[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]; r = rr[ok]
        vs = cv2.GaussianBlur(v.reshape(1, -1), (0, 0), 4)[0]; d = np.gradient(vs); sel = (r > 300) & (r < 540)
        if sel.sum() < 10: continue
        k = np.where(sel)[0][np.argmax(d[sel])]; rl = r[k]; P.append((X[ok][k], Y[ok][k])); side["right" if np.cos(a) > 0 else "left"].append(rl)
        pl = (r > rp + 20) & (r < rp + 60); dp = (r > rp + 60) & (r < rl)
        if pl.any() and dp.any(): plat.append(np.median(v[pl])); dips.append(v[dp].min())
    P = np.array(P); A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]; b = (P ** 2).sum(1); sol = np.linalg.lstsq(A, b, rcond=None)[0]
    xc, yc = sol[0], sol[1]; R = np.sqrt(sol[2] + xc ** 2 + yc ** 2); res = np.abs(np.hypot(P[:, 0] - xc, P[:, 1] - yc) - R)
    o = dict(name=nm, pupil_c=[round(cx, 1), round(cy, 1)], pupil_r=round(rp, 1), limbus_c=[round(xc, 1), round(yc, 1)], limbus_R=round(R, 1), fit_rms=round(float(np.sqrt((res ** 2).mean())), 1),
             n=len(P), r_left=round(float(np.median(side["left"])), 1), r_right=round(float(np.median(side["right"])), 1), pupil_minus_limbus_centre=[round(cx - xc, 1), round(cy - yc, 1)],
             iris_plateau=round(float(np.median(plat)), 1), limbal_dip=round(float(np.median(dips)), 1), pupil_grey=round(float(np.median(g[int(cy) - 60:int(cy) + 60, int(cx) - 60:int(cx) + 60])), 1))
    print(json.dumps(o)); return o, P, (xc, yc, R), (cx, cy, rp)
out = [fit(gr, "real"), fit(gm, "model")]
if len(sys.argv) > 3:
    ims = []
    for (o, P, (xc, yc, R), (cx, cy, rp)), g in zip(out, (gr, gm)):
        c = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for p in P: cv2.circle(c, (int(p[0]), int(p[1])), 3, (0, 255, 255), -1)
        cv2.circle(c, (int(xc), int(yc)), int(R), (0, 200, 0), 2); cv2.circle(c, (int(cx), int(cy)), int(rp), (0, 0, 255), 2)
        cv2.putText(c, f"{o['name']}: pupil r {o['pupil_r']:.0f}  limbus R {o['limbus_R']:.0f} (rms {o['fit_rms']})", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(c, f"pupil - limbus centre ({o['pupil_minus_limbus_centre'][0]:+.0f}, {o['pupil_minus_limbus_centre'][1]:+.0f}) px", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        ims.append(c[:1005, :1293])
    cv2.imwrite(sys.argv[3], cv2.resize(np.hstack(ims), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
