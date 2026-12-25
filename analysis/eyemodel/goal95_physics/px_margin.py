"""The CONTACT LINE of the upper lid on the eye, traced per frame: the lower edge of the lid margin or of its tear-meniscus highlight (bright
above -> darker below in both cases). Dynamic programming over columns, edge scale sigma 2 px, inside a prior band."""
from px_common import *
def trace(im, prior, half, xs=None, step=4, smooth=0.35, clip=6.0):
    """prior (len xs) rows, half (scalar or per column) search half-width -> rows, edge strength (grey / px)"""
    xs = np.arange(0, W, step) if xs is None else xs; g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.0); gy = (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / 2
    gx = (np.roll(g, -1, 1) - np.roll(g, 1, 1)) / 2; half = np.broadcast_to(half, len(xs)).astype(int); Hm = int(half.max()); K = 2 * Hm + 1
    slope = np.gradient(prior, xs); nn = np.sqrt(1 + slope ** 2); R = np.full((len(xs), K), -1e6)
    for i, x in enumerate(xs):
        y = np.round(prior[i]).astype(int) + np.arange(-half[i], half[i] + 1); ok = (y > 2) & (y < H - 3); yy = np.clip(y, 0, H - 1)
        e = (-gy[yy, x] + slope[i] * gx[yy, x]) / nn[i]; R[i, Hm - half[i]:Hm + half[i] + 1] = np.where(ok, np.clip(e, -1, clip), -1e6)
    C = R[0].copy(); B = np.zeros((len(xs), K), int); M = 6; pr = np.round(prior).astype(int)
    for i in range(1, len(xs)):
        best = np.full(K, -1e9); arg = np.zeros(K, int)
        for m in range(-M, M + 1):                               # offset change relative to the prior curve
            c = np.full(K, -1e9); s = slice(max(0, m), K + min(0, m)); c[s] = C[slice(max(0, -m), K + min(0, -m))]; c -= smooth * abs(m); up = c > best; best[up] = c[up]; arg[up] = m
        C = best + R[i]; B[i] = arg
    k = int(np.argmax(C)); off = np.zeros(len(xs), int)
    for i in range(len(xs) - 1, -1, -1): off[i] = k; k -= B[i][k] if i else 0
    y = pr + off - Hm; return xs, y.astype(float), R[np.arange(len(xs)), off]
KN = np.array([[0, 425], [100, 375], [230, 322], [400, 243], [600, 227], [760, 240], [820, 258], [900, 278], [1000, 315], [1060, 345], [1140, 402], [1210, 455], [1240, 485]], float)
def prior531(xs):
    """search prior at f531: the checked border where it is on the edge (x < 800), my reading of the meniscus highlight nasally"""
    b = DA.border531()[xs]; k = np.interp(xs, KN[:, 0], KN[:, 1]); w = np.clip((xs - 760) / 60, 0, 1); return b * (1 - w) + k * w
if __name__ == "__main__":
    im, _ = DA.frame(48686); xs = np.arange(0, 1241, 4); p = prior531(xs); x, y, e = trace(im, p, np.where(xs < 780, 14, 18), xs); b = DA.border531()[xs]
    for a, c in ((0, 200), (200, 800), (800, 1060), (1060, 1241)):
        m = (xs >= a) & (xs < c); print(a, c, "contact - checked border: median %.1f p90 |.| %.1f; edge med %.2f" % (np.median((y - b)[m]), np.percentile(np.abs((y - b)[m]), 90), np.median(e[m])))
    np.savez(DAT + "contact531.npz", x=x, y=y, e=e); rows = []
    for x0, y0 in ((60, 290), (330, 200), (760, 215), (1040, 330)):
        r = crop(im, x0, y0, 230, 110 if x0 < 1000 else 170); o = r.copy(); line(o, xs, b, x0, y0, 4, (255, 255, 0)); line(o, x, y, x0, y0, 4, (0, 0, 255)); rows.append(hst([text(r, f"RAW f531 x{x0} y{y0} x4"), text(o, "cyan checked border (quadratic), red traced contact line")]))
    cv2.imwrite(REV + "1a_contact_line_f531.png", vst(rows))
