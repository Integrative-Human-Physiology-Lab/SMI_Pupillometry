"""LANDMARK LASHES followed frame by frame through the lid opening (42957-42966, 42618-42624): A (long curled lash, tip visible, both clips), B (next curled lash, nasal of A), R (lowest rim lash with hooked tip, high
lid of clip 3 only). Guides placed by eye on consecutive frames, snapped to the dark line (+-9 px, dynamic programming). Picture px. -> marks.pkl, fig_marks.png. usage: cs_marks.py"""
import os, sys; sys.argv = ["x", "none"]; os.environ["DROP8"] = "1"
from cs_wide import *; from scipy.interpolate import make_interp_spline as MS
GD = {"A": {42957: [(1189, 439), (1221, 471), (1246, 496), (1286, 501), (1325, 500), (1371, 479)], 42958: [(1207, 439), (1243, 468), (1261, 486), (1300, 495), (1343, 493), (1386, 479)], 42959: [(1232, 411), (1264, 443), (1296, 459), (1343, 466), (1393, 461), (1439, 443)], 42960: [(1229, 404), (1268, 432), (1293, 446), (1343, 455), (1386, 450), (1429, 434)], 42961: [(1232, 400), (1268, 429), (1300, 441), (1343, 448), (1393, 441), (1429, 421)], 42966: [(1229, 386), (1268, 414), (1300, 430), (1350, 437), (1393, 431), (1429, 416)],
      42618: [(1182, 457), (1214, 486), (1243, 512), (1286, 526), (1325, 524), (1368, 509)], 42619: [(1179, 446), (1221, 486), (1250, 509), (1293, 520), (1332, 516), (1361, 505)], 42620: [(1171, 418), (1207, 454), (1236, 475), (1279, 481), (1318, 475)], 42621: [(1179, 386), (1207, 418), (1232, 436), (1268, 441), (1311, 432)], 42622: [(1171, 368), (1200, 400), (1232, 418), (1271, 421), (1307, 413), (1329, 396)], 42624: [(1171, 354), (1204, 386), (1232, 402), (1271, 406), (1307, 399), (1343, 379)]},
      "B": {42959: [(1139, 379), (1171, 404), (1207, 414), (1243, 414), (1286, 404)], 42960: [(1132, 361), (1164, 386), (1200, 401), (1243, 401), (1293, 382)], 42961: [(1129, 354), (1161, 379), (1193, 393), (1236, 395), (1293, 371)], 42966: [(1118, 339), (1154, 368), (1193, 382), (1236, 382), (1286, 364)], 42620: [(1068, 386), (1093, 414), (1118, 432)], 42621: [(1064, 339), (1093, 371), (1125, 386), (1164, 379), (1193, 368)], 42622: [(1064, 318), (1093, 350), (1129, 368), (1164, 361), (1186, 346)], 42624: [(1064, 304), (1093, 332), (1125, 346), (1164, 339), (1196, 325)]},
      "R": {42959: [(1236, 532), (1300, 544), (1357, 543), (1407, 529), (1446, 511)], 42960: [(1236, 529), (1307, 536), (1357, 532), (1407, 514), (1443, 496)], 42961: [(1229, 516), (1300, 525), (1357, 523), (1407, 507), (1443, 489)], 42966: [(1236, 500), (1300, 511), (1357, 507), (1407, 489), (1443, 471)]}}
def snap(g, f, w=9):
    g = np.array(g, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; n = max(12, int(s[-1] / 5)); x = np.linspace(0, s[-1], n); p = MS(s, g, k=min(3, len(g) - 1))(x); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; nr = np.stack([-t[:, 1], t[:, 0]], 1); o = np.arange(-w, w + .1, .5); C_ = np.stack([line(T32(p + k * nr)[None], f, 1.6, True)[0].numpy() for k in o], 1); D = C_.copy(); bk = np.zeros(D.shape, int); pen = .12 * (o[:, None] - o[None]) ** 2
    for i in range(1, n): q = D[i - 1][None] - pen; bk[i] = q.argmax(1); D[i] += q.max(1)
    j = [int(D[-1].argmax())]
    for i in range(n - 1, 0, -1): j.append(bk[i][j[-1]])
    j = np.array(j[::-1]); off = cv2.GaussianBlur(o[j].astype(np.float32)[None], (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE)[0]; return p + off[:, None] * nr, C_[np.arange(n), j]
if __name__ == "__main__":
    MK = {}
    for m, d in GD.items():
        for f, g in d.items(): MK.setdefault(f, {})[m] = snap(g, f)
    pickle.dump(MK, open(O + "marks.pkl", "wb")); I = []
    for f in sorted(MK):
        im = np.clip(cv2.resize(raw(f)[290:570, 1040:1451], None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC) * 1.4, 0, 255).astype(np.uint8); im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR); cv2.putText(im, str(f), (10, 600), 0, 1, (255, 255, 255), 2)
        for (m, (p, c)), col in zip(MK[f].items(), ((0, 0, 255), (0, 200, 255), (255, 200, 0))): cv2.polylines(im, [((p - [1040, 290] + .5) * 2.2).astype(np.int32)], False, col, 1, cv2.LINE_AA); print(f, m, "dark-line score med %.2f min %.2f" % (np.median(c), c.min()), "ends", p[0].round(), p[-1].round())
        I.append(im)
    while len(I) % 3: I.append(I[0] * 0)
    cv2.imwrite(O + "fig_marks.png", np.vstack([np.hstack(I[k:k + 3]) for k in range(0, len(I), 3)]))
