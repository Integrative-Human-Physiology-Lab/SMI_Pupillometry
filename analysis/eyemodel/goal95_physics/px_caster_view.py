"""Each source puts the caster of the nice shadow at a definite 3D place; the camera must then SEE an object there. Predicted caster outline (corner,
left edge point, right edge point) drawn in raw samples at several lid openings, per source."""
from px_source import *
mm, m = hour(); z = np.load(DAT + "smap_nasal.npz"); u = z["use"]; T_ = dict(S); T_.pop("LED_T"); COL = dict(LED_N_near=(0, 0, 255), LED_N_far=(0, 165, 255), T_mirror=(0, 255, 0), other_unit_N=(255, 0, 255), other_unit_T=(255, 128, 0)); F = {k: fit(L=L).x[:9].reshape(3, 3) for k, L in T_.items()}
con = np.load(DAT + "contact531.npz"); 
for k, X in F.items(): p = proj(X); print("%-14s caster seen at f531 px: corner %s left %s right %s | contact line there y %.0f -> corner is %.0f px %s it" % (k, *p.round(0).astype(int).tolist(), np.interp(p[0, 0], con["x"], con["y"]), abs(p[0, 1] - np.interp(p[0, 0], con["x"], con["y"])), "BELOW" if p[0, 1] > np.interp(p[0, 0], con["x"], con["y"]) else "above"))
rows = []
for a0 in (-5, -1, 3, 8):
    j = int(np.argmin(np.abs(R[:, 1] - a0) + 10 * (R[:, 14] < .9))); im = grey(mm, u[int(R[j, 0])]); ps = PSS[j]; bk = lambda q: proj(((eye_hit(rays(q[:, 0], q[:, 1]), P531)[0] - P531.T) @ P531.R) @ ps.R.T + ps.T); sh = bk(np.stack([F2[j], C[j], F1[j]])); c0 = sh[1].astype(int); X0, Y0 = c0[0] - 110, c0[1] - 230; r = crop(im, X0, Y0, 260, 260, 2.6); o = r.copy(); line(o, sh[:, 0], sh[:, 1], X0, Y0, 2.6, (255, 255, 0), 2)
    for k, X in F.items(): p = proj((X[[2, 0, 1]] - P531.T) @ Mj[j].T + ps.T); line(o, p[:, 0], p[:, 1], X0, Y0, 2.6, COL[k], 2)
    rows.append(np.vstack([text(r, f"RAW lid {R[j, 1]:.1f} deg"), text(o, "cyan shadow; caster if red N near, orange N far, green T mirror")]))
cv2.imwrite(REV + "7b_caster_must_be_visible.png", hst(rows))
