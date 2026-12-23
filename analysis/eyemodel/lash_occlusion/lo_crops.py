"""LASH_OCCLUSION: raw-pixel crop sheet. Input JSON list of {sub, eye, cond, i, k, title}; for each, the analysis frame is
decoded exactly as the record (sequential, lo_common.frames), and a crop centred on the pupil-edge point at angle k is shown
twice at x3 nearest-neighbour: RAW alone | overlay (cyan = record gradient edge points, red = intensity edge points,
grey dots = the +-15 px annulus about the fitted boundary, yellow ticks = angles flagged crossed by the band detector,
magenta = model-projected detector strands where given).  usage: python lo_crops.py spec.json out.png [crop_half_px] [zoom]"""
import sys, os, json, numpy as np, cv2
cv2.setNumThreads(1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lo_common as L
spec = json.load(open(sys.argv[1])); outp = sys.argv[2]; HALF = int(sys.argv[3]) if len(sys.argv) > 3 else 45; Z = int(sys.argv[4]) if len(sys.argv) > 4 else 3
need = {}
for j, s in enumerate(spec): need.setdefault((s['sub'], s['eye'], s['cond']), {}).setdefault(s['i'], []).append(j)
tiles = [None] * len(spec); TH = L.TH
for (sub, eye, cond), want in need.items():
    D = L.load_record(sub, eye)[cond]; B = np.load("%s/bands/%s_%s.npy" % (L.OUT, sub, eye), allow_pickle=True).item()[cond]
    for c, i, x, g in L.frames(sub, eye, only=[cond]):
        if i > max(want): break
        if i not in want: continue
        cx, cy = D['C'][i, :2]; rf = B['rfit'][i].astype(float)
        for j in want[i]:
            s = spec[j]; k = s['k']; ex, ey = cx + rf[k] * np.cos(TH[k]), cy + rf[k] * np.sin(TH[k])
            x0, y0 = int(round(ex)) - HALF, int(round(ey)) - HALF
            pad = np.pad(g, HALF + 5, mode='edge'); crop = pad[y0 + HALF + 5:y0 + 3 * HALF + 6, x0 + HALF + 5:x0 + 3 * HALF + 6]
            big = cv2.resize(crop, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST); raw = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR); ov = raw.copy()
            P = lambda X, Y: (int((X - x0 + 0.5) * Z), int((Y - y0 + 0.5) * Z))
            for kk in range(360):
                for d in (-15, 15):
                    cv2.circle(ov, P(cx + (rf[kk] + d) * np.cos(TH[kk]), cy + (rf[kk] + d) * np.sin(TH[kk])), 1, (150, 150, 150), -1)
                for R_, col in ((D['RG'][i], (255, 255, 0)), (D['RI'][i], (0, 0, 255))):
                    if np.isfinite(R_[kk]): cv2.circle(ov, P(cx + R_[kk] * np.cos(TH[kk]), cy + R_[kk] * np.sin(TH[kk])), 2, col, -1)
            for kk in s.get('crossed', []):
                a = P(cx + (rf[kk] + 17) * np.cos(TH[kk]), cy + (rf[kk] + 17) * np.sin(TH[kk])); b = P(cx + (rf[kk] + 24) * np.cos(TH[kk]), cy + (rf[kk] + 24) * np.sin(TH[kk]))
                cv2.line(ov, a, b, (0, 255, 255), 2)
            for poly in s.get('strands', []):
                q = np.array([P(*p) for p in poly], np.int32); cv2.polylines(ov, [q], False, (255, 0, 255), 1)
            t = np.zeros((26, 2 * big.shape[1] + 6, 3), np.uint8); cv2.putText(t, s.get('title', ''), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles[j] = np.vstack([t, np.hstack([raw, np.zeros((big.shape[0], 6, 3), np.uint8), ov])])
blank = np.zeros_like([t for t in tiles if t is not None][0]); tiles = [t if t is not None else blank for t in tiles]
nc = 3; rows = [np.hstack(sum([[tiles[r * nc + c] if r * nc + c < len(tiles) else blank, np.zeros((blank.shape[0], 10, 3), np.uint8)] for c in range(nc)], [])) for r in range((len(tiles) + nc - 1) // nc)]
cv2.imwrite(outp, np.vstack(sum([[r, np.zeros((10, r.shape[1], 3), np.uint8)] for r in rows], [])))
print("wrote", outp)
