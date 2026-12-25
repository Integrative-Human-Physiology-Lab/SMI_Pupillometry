"""PHYSICS LAYER: what the picture would be without lashes, from geometry (no lash, no free-form background).
  contact   per-frame lid contact line (picture rows at columns xs) lifted onto the eye (sclera / cornea spheres)
  iris      camera ray refracted at the cornea (n 1.3375) onto the iris plane; pupil = low-order outline rp(theta) on that plane
  light     LED_temporal + LED_nasal (cos^n beams aimed at the globe, 1 / r^2, Lambert) + a goggle-fixed broad field (ring 22-70 deg about
            the camera direction, band_physics); each light's visibility past the LID: the light path leaves the eye surface at E (iris:
            through the cornea by the refracted path; sclera: E = the point) and must clear the contact line at E and the anterior edge
            of the 1.36 mm margin on its way out
Everything per picture pixel, on a grid of step px, returned as dict of maps. CPU numpy."""
from px_common import *
THICK = 1.36; NEXP = np.log(0.5) / np.log(np.cos(np.radians(25)))
def field_dirs(n_az=16, els=(28, 40, 52, 64)):
    f = -CAM.fwd; D, w = [], []
    for e in els:
        for k in range(n_az):
            a = 2 * np.pi * (k + 0.5 * (e in (40, 64))) / n_az; e_ = np.radians(e); D.append(np.cos(e_) * f + np.sin(e_) * (np.cos(a) * CAM.rt + np.sin(a) * CAM.up)); w.append(np.sin(e_))
    w = np.array(w); return np.array(D), w / w.sum()
class Contact:
    def __init__(s, xs, ys, ps):
        P, n, c = eye_hit(rays(xs, ys), ps); ok = np.isfinite(P).all(1); P, n = P[ok], n[ok]; o = np.argsort(P[:, 0]); s.B = P[o]; s.A = (P + THICK * n)[o]; o2 = np.argsort(s.A[:, 0]); s.A = s.A[o2]; s.n = n[o]
    def yB(s, x): return np.interp(x, s.B[:, 0], s.B[:, 1])
    def yA(s, x): return np.interp(x, s.A[:, 0], s.A[:, 1])
def entry(X, w, ps, it=5):
    """iris points X -> corneal exit point E of the path that leaves toward direction w (unit, per point or per call); nan if none"""
    w = np.broadcast_to(w, X.shape); u = w.copy(); E = X
    for _ in range(it):
        t = sph(X, u, ps.cc, COR_R)[1]; E = X + t[..., None] * u; n = unit(E - ps.cc); wo = refract(u, -n, N_EYE); u = unit(u + (w - wo) / N_EYE)
    bad = np.linalg.norm(np.cross(E - ps.cc, ps.axis), axis=-1) > 6.05; E = np.where(bad[..., None], np.nan, E); return E
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def lid_clear(E, w, ct, ps, cor, soft=0.05):
    """1 = the path from surface point E toward w clears the lid (contact line at E, anterior margin edge at the outer shell)"""
    v1 = smooth((ct.yB(E[..., 0]) - E[..., 1] + soft) / (2 * soft)); c = ps.cc if cor else ps.T; r = (COR_R if cor else SCL_R) + THICK
    t = sph(E, np.broadcast_to(w, E.shape), c, r)[1]; Q = E + t[..., None] * w; v2 = smooth((ct.yA(Q[..., 0]) - Q[..., 1] + 3 * soft) / (6 * soft)); return np.nan_to_num(v1 * v2)
def led_E(L, X, n):
    d = L - X; r2 = (d * d).sum(-1); l = d / np.sqrt(r2)[..., None]; return np.clip((n * l).sum(-1), 0, None) / r2, l
def layer(ps, xs, ys, pupil=None, nasal="Nnear", step=3, x0=0, y0=0, w=W, h=H, field=True):
    """-> dict: x, y grids; role (0 lid, 1 sclera, 2 iris, 3 pupil); EN, ET, EF unshadowed irradiance per unit source; VN, VT, VF lid visibility"""
    x, y = np.meshgrid(np.arange(x0, x0 + w, step, float), np.arange(y0, y0 + h, step, float)); d = rays(x, y); Xi, Pc = iris_hit(d, ps); P, n, cor = eye_hit(d, ps); ct = Contact(xs, ys, ps)
    yb = np.interp(x[0], xs, ys)[None]; q = Xi - ps.ic; th = np.arctan2(q @ ps.ev, q @ ps.eu); rho = np.linalg.norm(q, axis=-1)
    iris = np.isfinite(rho) & (rho < LIM_R); role = np.where(iris, 2, 1); role = np.where(~np.isfinite(P[..., 0]), 0, role)
    if pupil is not None: role = np.where(iris & (rho < pupil(th)), 3, role)
    role = np.where(y < yb, 0, role); R = dict(x=x, y=y, role=role, rho=rho, th=th, P=P, X=np.where(iris[..., None], Xi, P)); eye = role > 0; ii, ss = role >= 2, role == 1
    dirs, wd = field_dirs(); Rec = R["X"]; nr = np.where(ii[..., None], ps.axis, n)
    for k, L in (("N", LED[nasal]), ("T", LED["T"])):
        E_, l = led_E(L, Rec, nr); V = np.zeros(x.shape); 
        if ii.any(): e = entry(Rec[ii], l[ii], ps); V[ii] = lid_clear(e, l[ii], ct, ps, True)
        V[ss] = lid_clear(Rec[ss], l[ss], ct, ps, False); R["E" + k], R["V" + k] = E_ * 1000, V
    if field:
        num, den = np.zeros(x.shape), np.zeros(x.shape)
        for dv, wt in zip(dirs, wd):
            c = np.clip(nr @ dv, 0, None) * wt; V = np.zeros(x.shape)
            if ii.any(): e = entry(Rec[ii], dv, ps); V[ii] = lid_clear(e, np.broadcast_to(dv, e.shape), ct, ps, True)
            V[ss] = lid_clear(Rec[ss], np.broadcast_to(dv, Rec[ss].shape), ct, ps, False); num += c * V; den += c
        R["EF"], R["VF"] = den, num / np.maximum(den, 1e-9)
    return R
def full(R, key, w=W, h=H): return cv2.resize(R[key].astype(np.float32), None, fx=R["x"][0, 1] - R["x"][0, 0], fy=R["x"][0, 1] - R["x"][0, 0], interpolation=cv2.INTER_LINEAR)[:h, :w]
def pupil_edge(im, c, r0, nth=180, half=30):
    """raw pupil edge: per angle the steepest dark -> bright step of the sigma 2 radial profile within r0 +- half; -> theta, points px"""
    t = np.linspace(0, 2 * np.pi, nth, endpoint=False); r = np.arange(r0 - half, r0 + half, 0.5); g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.0)
    mx = (c[0] + r[None] * np.cos(t)[:, None]).astype(np.float32); my = (c[1] + r[None] * np.sin(t)[:, None]).astype(np.float32); p = cv2.remap(g, mx, my, cv2.INTER_LINEAR); d = np.gradient(p, axis=1); d[:, p.max(0) > 1e9] = 0
    sat = p > 150; d = np.where(cv2.dilate(sat.astype(np.uint8), np.ones((1, 25), np.uint8)) > 0, 0, d); k = d.argmax(1); rr = r[k]; ok = (d.max(1) > 1.0) & (np.abs(rr - np.median(rr)) < 15); return t, np.stack([c[0] + rr * np.cos(t), c[1] + rr * np.sin(t)], 1), ok
def fit_circle(q):
    A = np.c_[2 * q, np.ones(len(q))]; s = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]; return s[:2], np.sqrt(s[2] + s[:2] @ s[:2])
def pupil_model(im, ps, c, r0, n_eye=N_EYE):
    """circle on the iris plane through the refracted raw edge -> centre (u, v mm), radius mm, residual px (after re-projection)"""
    t, p, ok = pupil_edge(im, c, r0); X = iris_hit(rays(p[:, 0], p[:, 1]), ps, n_eye)[0]; ok &= np.isfinite(X).all(1); q = np.stack([(X - ps.ic) @ ps.eu, (X - ps.ic) @ ps.ev], 1)
    for _ in range(3): cc, r = fit_circle(q[ok]); e = np.linalg.norm(q - cc, axis=1) - r; ok &= np.abs(e) < 0.12
    return cc, r, e, ok, p
def pupil_px(cc, r, ps, n_eye=N_EYE, n=180):
    t = np.linspace(0, 2 * np.pi, n); X = ps.ic + (cc[0] + r * np.cos(t))[:, None] * ps.eu + (cc[1] + r * np.sin(t))[:, None] * ps.ev; return iris_to_px(X, ps, n_eye)
if __name__ == "__main__":
    im, _ = DA.frame(48686); c0 = (569.0, 519.0); cc, r, e, ok, p = pupil_model(im, P531, c0, 246); print("f531 pupil on the iris plane: centre", cc.round(3), "radius %.3f mm, residual rms %.2f px (n %d)" % (r, np.sqrt((e[ok] ** 2).mean()) * 60, ok.sum()))
    q = pupil_px(cc, r, P531); qu = pupil_px(cc, r, P531, 1.0); L = P531.ic + LIM_R * (np.cos(np.linspace(0, 2 * np.pi, 361))[:, None] * P531.eu + np.sin(np.linspace(0, 2 * np.pi, 361))[:, None] * P531.ev)
    print("pupil px radius refracted %.1f, same true radius unrefracted %.1f" % (np.ptp(q[:, 0]) / 2, np.ptp(qu[:, 0]) / 2)); np.savez(DAT + "pupil531.npz", cc=cc, r=r)
    rows = []
    for x0, y0 in ((290, 420), (700, 430), (480, 235), (480, 700), (140, 480), (890, 420)):
        a = crop(im, x0, y0, 160, 110); o = a.copy(); line(o, q[:, 0], q[:, 1], x0, y0, 4, (0, 0, 255)); line(o, qu[:, 0], qu[:, 1], x0, y0, 4, (0, 255, 255)); l = proj(P531.T + 10.478 * P531.axis + LIM_R * (np.cos(np.linspace(0, 2 * np.pi, 361))[:, None] * P531.eu + np.sin(np.linspace(0, 2 * np.pi, 361))[:, None] * P531.ev)); line(o, l[:, 0], l[:, 1], x0, y0, 4, (0, 255, 0)); rows.append(hst([text(a, f"RAW f531 x{x0} y{y0} x4"), text(o, "red refracted, yellow unrefracted pupil; green limbus")]))
    cv2.imwrite(REV + "3a_pupil_limbus_f531.png", vst(rows))
