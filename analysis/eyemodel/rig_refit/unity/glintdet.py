"""Glint detector shared by the real BN f531 picture and the Unity VirtualCam render (same definition for both).
Main glints: centroid of the connected bright component (>= thr) containing the brightest pixel near the expected spot.
Medium glint: intensity-weighted centroid of the white top-hat (radius 7) above half its peak, near the expected spot.
Coordinates: picture px (x right, y down) of the image passed in."""
import numpy as np, cv2
def grey(img):
    img = np.asarray(img); return img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
def main_glint(g, xy, win=40, thr=None):
    g = grey(g).astype(np.float32); x0, y0 = int(round(xy[0])), int(round(xy[1]))
    sl = (slice(max(0, y0 - win), y0 + win + 1), slice(max(0, x0 - win), x0 + win + 1)); w = g[sl]
    pk = float(w.max()); t = (0.9 * pk) if thr is None else thr
    n, lab, st, cen = cv2.connectedComponentsWithStats((w >= t).astype(np.uint8), 8)
    iy, ix = np.unravel_index(int(np.argmax(w)), w.shape); k = lab[iy, ix]
    cx, cy = cen[k]; return dict(x=float(cx + sl[1].start), y=float(cy + sl[0].start), area=int(st[k, cv2.CC_STAT_AREA]), peak=pk, thr=float(t))
def medium_glint(g, xy, win=20, r=7):
    g = grey(g).astype(np.float32); th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    x0, y0 = int(round(xy[0])), int(round(xy[1])); sl = (slice(max(0, y0 - win), y0 + win + 1), slice(max(0, x0 - win), x0 + win + 1)); w = th[sl]
    pk = float(w.max()); iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    n, lab, st, cen = cv2.connectedComponentsWithStats((w >= 0.5 * pk).astype(np.uint8), 8); m = lab == lab[iy, ix]
    yy, xx = np.nonzero(m); ww = w[m]
    return dict(x=float((xx * ww).sum() / ww.sum() + sl[1].start), y=float((yy * ww).sum() / ww.sum() + sl[0].start), tophat=pk, area=int(m.sum()))
