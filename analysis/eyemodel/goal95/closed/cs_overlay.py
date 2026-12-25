"""raw | raw + strands (projected WITH the frame's fitted pose and deformation; red = upper, cyan = lower, only the visible part, contrast > 0.1) | model | residual x4. usage: cs_overlay.py TAG FRAMES x0,x1,y0,y1 SCALE OUT"""
from cs_eval import *
TAG, FR, BX, SC, OUTF = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]; M = load_model(TAG); F = M.fields(); x0, x1, y0, y1 = BX; col = []
for g in FR:
    p0, zz = INITF(M, g); r, p = std_fit(lambda dp, b, _: M.render(*compose(p0, dp), zz, b, F), g); Rm, tv = compose(p0, T32(r["dp"])); o = IA[ix[g]]; m = MA[ix[g]]; print(g, r)
    up = lambda a: cv2.cvtColor(cv2.resize(np.clip(a[y0:y1, x0:x1], 0, 255).astype(np.uint8), None, fx=SC, fy=SC, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); a = up(o * 1.6); b = a.copy()
    for S, Fx, c in ((M.lo, F[1], (255, 200, 0)), (M.up, F[0], (0, 0, 255))):
        with torch.no_grad(): q, _ = S.place(Rm, tv, zz, Fx, M.K); w, am, rd = S.attrs(); con = (am * w / torch.sqrt(w ** 2 + PSF ** 2)).cpu().numpy(); q = q.cpu().numpy(); dk = S.lr.mean(1).cpu().numpy() < -4
        for k in range(len(q)):
            for j in range(NS):
                if con[k, j] > 0.1 and dk[k]: cv2.line(b, *[tuple(int(v) for v in ((q[k, jj] - [x0, y0] + 0.5) * SC)) for jj in (j, j + 1)], c, 1, cv2.LINE_AA)
    col.append(np.concatenate([a, b, up(p * 1.6), up(128 + 4 * (o - p) * m)], 0 if (x1 - x0) > 1.5 * (y1 - y0) else 1))
cv2.imwrite(OUT95 + OUTF, np.concatenate(col, 0))
