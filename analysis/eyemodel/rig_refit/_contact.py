import numpy as np, cv2, glob, os, sys
O = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; rids = sys.argv[2:]; tiles = []
for r in rids:
    cr = np.load(O + "crops/%s.npz" % r); ks = sorted(cr.files, key=int); k = ks[int(sys.argv[1]) % len(ks)]; im = cv2.cvtColor(cr[k], cv2.COLOR_GRAY2BGR)
    z = np.load(O + "glints/%s.npz" % r); R = z["rows"]; C = z["comps"]; P = np.load(O + "glints/%s_pairs.npz" % r)["rows"]; i = np.where(R[:, 0] == int(k))[0][0]
    cv2.circle(im, (int(R[i, 2] - 235), int(R[i, 3])), int(R[i, 4]), (0, 255, 255), 2)
    for c in C[(C[:, 0] == int(k)) & (C[:, 5] >= 12)]: cv2.circle(im, (int(c[8] - 235), int(c[9])), 8, (0, 0, 255), 2)
    p = P[i]
    if np.isfinite(p[5]):
        cv2.drawMarker(im, (int(p[5] - 235), int(p[6])), (0, 255, 0), cv2.MARKER_CROSS, 40, 3); cv2.drawMarker(im, (int(p[7] - 235), int(p[8])), (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.putText(im, "%s g%s" % (r, k), (10, 50), 0, 1.6, (0, 255, 0), 3); tiles.append(cv2.resize(im, (580, 432)))
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]; cv2.imwrite(O + "_scratch/contact_%s.jpg" % sys.argv[1], np.vstack(rows))
