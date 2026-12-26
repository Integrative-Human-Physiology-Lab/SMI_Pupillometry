"""closing-lid data for the fine map: the 46 closures of dir_clips.npz (lash-registered moments, nasal crop) + Valentin's clip 49996-50060. Common lash coordinates = shift against frame 50009. -> data/fine_prep_close.npz (same layout as fine_prep.npz)"""
import px_holes as HO; from px_holes import *; import px_full as FU
import px_fine as FI; from px_fine import E_, EX, sm, nconv, STEP
def vals(im, line, yb=1e9):
    """high-passed log light; valid = below the lash line, no glint / thin lash / pupil"""
    u = u8(np.round(im)); g = cv2.GaussianBlur(im, (0, 0), 1.2); bh = cv2.morphologyEx(u8(g), cv2.MORPH_BLACKHAT, np.ones((1, 13), np.uint8)); th = cv2.morphologyEx(u8(g), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)); dk = cv2.GaussianBlur(im, (0, 0), 3) < 45; bad = cv2.dilate(((bh > 12) | (th > 16) | (u > 200) | dk).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; y = np.arange(im.shape[0])[:, None]; m = (~(bad | (y < line[None] + 2) | (im < 5))).astype(np.float32); l = np.log(np.maximum((np.maximum(im, 15) - 14) / 241, 1e-4)).astype(np.float32) / .45; a, wa = nconv(l, m, 2.5); b, wb = nconv(l, m, 20.); return a - b, np.where((wa > .55) & (wb > .2), 1., 0.).astype(np.float32)
def main():
    HO.frame0(); z = np.load(DAT + "dir_clips.npz", allow_pickle=True); C = list(z["C"]); x0, y0 = int(z["x0"]), int(z["y0"]); bl = lambda im: cv2.GaussianBlur(im, (0, 0), 1.5); T0 = {}; tref = im2("b", 50009, "K1")[-1]
    for g0, m in FU.KEY.items(): tp = im2(m, g0, "K1")[-1]; T0[g0] = (m, tp, np.asarray(A[G.index(g0)]).astype(np.float32))
    # link the keys to 50009 by matching the lash patch around the K1 tip
    def patch(I, t, w=260, h=90): x, y = int(t[0]) - 60, int(t[1]) - 80; return x, y, bl(I)[y:y + h, x:x + w]
    xr, yr, tr = patch(T0[50009][2], tref); KO = {}
    for g0, (m, tp, I) in T0.items(): r = cv2.matchTemplate(bl(I)[int(tp[1]) - 120:int(tp[1]) + 60, int(tp[0]) - 100:int(tp[0]) + 260], tr, cv2.TM_CCOEFF_NORMED); _, v, _, q = cv2.minMaxLoc(r); KO[g0] = np.array([q[0] + int(tp[0]) - 100 - xr, q[1] + int(tp[1]) - 120 - yr], float); KO[g0] = KO[g0] if v > .6 else (tp - tref); print("key", g0, "patch offset", KO[g0], "K1-tip offset", (tp - tref).round(1), "ncc %.2f" % v)
    S = []
    for ci, c in enumerate(C):
        if 49900 < c["first"] < 50100: continue
        for q in c["mom"]: S.append((len(S), 1000 + ci, q["frames"][len(q["frames"]) // 2], np.array(q["shift"]) + KO[c["key"]], q["im"], x0, y0, len(q["frames"])))
    Z = np.load(DAT + "clipb_frames.npz"); GB = Z["g"].tolist(); last = {}
    for g in range(49996, 50061):
        I = Z["A"][GB.index(g)].astype(np.float32); b = (0,)
        for g0 in (50009, 50041):
            m, tp, J = T0[g0]; X, Y, T = patch(J, tp); w = bl(I)[Y - 90:Y + 180, X - 60:X + 320]; r = cv2.matchTemplate(w, T, cv2.TM_CCOEFF_NORMED); _, v, _, q = cv2.minMaxLoc(r); b = max(b, (v, q[0] - 60 + KO[g0][0], q[1] - 90 + KO[g0][1]))
        if b[0] > .7: S.append((len(S), 0, g, np.array(b[1:3]), I[y0:, x0:][:750], x0, y0, 1)); last[g] = (round(b[0], 2), int(b[1]), int(b[2]))
    print("Valentin's clip, registered frames:", len(last), {g: last[g] for g in list(last)[::4]})
    st = np.array([s[1] for s in S]); rl = tref[1] + np.maximum(10, .55 * (np.arange(W) - tref[0]) + 6); P0 = np.zeros((len(S), 2)); V = np.zeros((len(S), len(E_)), np.float16); M = np.zeros((len(S), len(E_)), bool); XY = np.zeros((len(S), len(E_), 2), np.float32); ok = np.zeros(len(S), bool); qual = []
    for s in np.unique(st):
        K = np.where(st == s)[0]; K = K[np.argsort([S[k][3][1] for k in K])]; low0 = max(S[k][3][1] for k in K); T = None
        for k in K:                                   # start with the highest lid
            _, _, g, sh, im, a0, b0, n = S[k]; X = np.arange(im.shape[1]) + a0; line = np.interp(X - sh[0], np.arange(W), rl) + sh[1] - b0; v, w = vals(im, line); f = lambda dx, dy: (sm(v, E_[:, 0] + dx - a0, E_[:, 1] + dy - b0, 0), sm(w, E_[:, 0] + dx - a0, E_[:, 1] + dy - b0, 0) > .8); low = E_[:, 1] > np.interp(E_[:, 0], np.arange(W), rl) + low0 + 25
            if T is None: T = f(0, 0); d = (0., 0.); q = 1.
            else:
                def cost(d): a, m = f(*d); m = m & T[1] & low; return -np.corrcoef(a[m], T[0][m])[0, 1] if m.sum() > 200 else 0
                d = min(((x, y) for x in range(-12, 13, 3) for y in range(-12, 13, 3)), key=cost)
                for h in (1.5, .75): d = min(((d[0] + x, d[1] + y) for x in (-h, 0, h) for y in (-h, 0, h)), key=cost)
                q = -cost(d)
            qual.append(q)
            if q < .5: continue
            V[k], M[k] = f(*d); XY[k] = E_ + d; ok[k] = True
    print("eye-registered", ok.sum(), "of", len(ok), "corr median %.2f" % np.median(qual)); n = {s: (ok & (st == s)).sum() for s in np.unique(st)}; ok &= np.array([n[s] >= 3 for s in st]); K = np.where(ok)[0]; g = np.array([S[k][2] for k in K]); sh = np.array([S[k][3] for k in K]); u = np.unique(st[K], return_inverse=True)[1]; X4 = np.arange(363) * 4.
    lid = np.array([np.interp(X4 - s[0], np.arange(W), rl) + s[1] for s in sh], np.float32); np.savez(DAT + "fine_prep_close.npz", V=V[K], M=M[K], XY=XY[K], C=np.c_[np.zeros(len(K)), sh[:, 0], np.zeros((len(K), 2)), sh[:, 1]], g=g, st=u, lid=lid, ref_lid=np.interp(X4, np.arange(W), rl), n=np.array([S[k][7] for k in K]), tref=tref)
    print("samples", len(K), "closures", u.max() + 1, "blocks", dict(zip(*[x.tolist() for x in np.unique(g // 9000, return_counts=True)])), "| lash dy pct", np.percentile(sh[:, 1], [5, 50, 95]).round(0), "| range per closure", np.percentile([np.ptp(sh[u == q, 1]) for q in range(u.max() + 1)], [10, 50, 90]).round(0), "| valid points per sample", int(M[K].sum(1).mean()), "| Valentin's clip samples", int(((g > 49990) & (g < 50061)).sum()))
if __name__ == "__main__": main()
