"""GLINT_SHAPE figure: raw glint crops x8 (nearest neighbour, true pixels) with the fitted convolved-source model overlaid as
contours (cyan = model at grey 250 / 150 / 70; red = the same levels in the raw frame), plus the residual (model - raw, x3 gain,
grey 128 = 0). Usage: python gs10_crops_fig.py <rid> <out.png> <frame> [<frame> ...]"""
import sys, numpy as np, cv2
import gs_model as m, gs03_fit as gf
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
Z = 8

def contours(img, lv):
    return cv2.findContours((img >= lv).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]

def panel(cr, g, label):
    s = cr.shape[0]; big = cv2.resize(cr, (s * Z, s * Z), interpolation=cv2.INTER_NEAREST); big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    for lv in (250, 150, 70):
        for col, im in (((0, 0, 255), cr), ((255, 255, 0), g)):
            up = cv2.resize(im.astype(np.float32), (s * Z, s * Z), interpolation=cv2.INTER_LINEAR)
            cv2.drawContours(big, contours(up, lv), -1, col, 1)
    res = np.clip(128 + 3 * (g - cr.astype(float)), 0, 255).astype(np.uint8)
    res = cv2.cvtColor(cv2.resize(res, (s * Z, s * Z), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    out = np.hstack([big, res]); cv2.putText(out, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    return out

def run(rid, outp, frames, extra=None):
    CT = np.load(D + rid + "_T.npy", mmap_mode="r"); CN = np.load(D + rid + "_N.npy", mmap_mode="r"); rows = []
    for i in frames:
        row = []
        for nm, C in (("T", CT), ("N", CN)):
            s = gf.SIZES[nm]; P = gf.prep(np.asarray(C[i]), s, m.GAMMA)
            if P is None: continue
            cr, bg, w, p0 = P; R = m.Renderer(s, ss=1); q, g = m.fit(cr, R, p0, bg, weight=w)
            lab = "%s f%d A %.1f B %.1f phi %.0f c %.1f rms %.1f" % (nm, i, q["A"], q["B"], np.degrees(q["phi"]) % 180, q["c"], q["rms"])
            if extra: lab += " " + extra.get(i, "")
            p = panel(cr, g, lab)
            if nm == "N":   # pad N (48) to T height (64)
                p = cv2.copyMakeBorder(p, 0, (64 - 48) * Z, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            row.append(p)
        if len(row) == 2: rows.append(np.hstack(row))
    cv2.imwrite(outp, np.vstack(rows))

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
