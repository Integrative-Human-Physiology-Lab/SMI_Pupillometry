"""Observations for montecarlo_v2 at FULL resolution (the camera's own pixels; no 2x2 averaging, no smoothing of the data).
  clean   : fixed-pattern offset of the video part removed, hot / dead pixels filled (closure agent's cl8 cleaning, same calib files
            as v1 mc_views); nothing else.
  sparkle : bright specular texture of the oily skin and glints (white top-hat > 18 grey over a 15 px ellipse, or > 230), dilated
            by 2 px -> excluded from every score (a lash model cannot explain them, a smooth background cannot either).
  band    : the lash band of f531 = per picture column, rows from (lid border - 330) to (border + 15): every pixel where an upper lash
            of the detector or the v1 posterior projects (detector strands reach 0..414 px, border 227..553 px).
  thirds  : by picture column relative to the f531 pupil column (fullrec: 801.2 full px = 566.2 picture px): temporal < -250 px,
            central -250..+250, nasal > +250 (image-right = nasal for this left eye; v1 convention).
  tiles   : one render view per third, with 40 px of overlap for the blur (scored only inside its own third)."""
import numpy as np, cv2, os
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT = LM + "montecarlo_v2/"; FR = OUT + "frames/"
OFF, W, H = 235, 1451, 1080
CAL = {0: "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz",
       1: "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz"}
PART0_N = 49380; F531 = 48686; HELD = (48683, 48689)
CX531_PIC = 801.17645 - OFF
_cal = {}
def calib(part):
    if part not in _cal:
        c = np.load(CAL[part]); fpn = c["pix_mean_dev"].astype(np.float32)[:, OFF:OFF + W]; bad = np.zeros((H, W), np.uint8)
        for y, x in np.r_[c["hot"], c["dead"]]:
            if OFF <= x < OFF + W: bad[y, x - OFF] = 1
        _cal[part] = (fpn, cv2.dilate(bad, np.ones((3, 3), np.uint8)) > 0)
    return _cal[part]
def clean(im, g):
    fpn, bad = calib(0 if g < PART0_N else 1); x = im.astype(np.float32) - fpn
    m = cv2.medianBlur(np.clip(x, 0, 255).astype(np.uint8), 5).astype(np.float32); x[bad] = m[bad]; return np.clip(x, 0, 255), bad
def frame(g):
    im = cv2.imread(FR + f"g{g}.png", 0)
    if im is None: raise FileNotFoundError(f"g{g}: run mc2_grab.py")
    return clean(im, g)
def sparkle(full, bad):
    g = np.clip(full, 0, 255).astype(np.uint8)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = ((th > 18) | (g > 230) | bad).astype(np.uint8); return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
def border531(): return np.load(LM + "fullrec/f531_border.npy").astype(np.float64)
def band_mask(border=None, up=330, down=15):
    b = border531() if border is None else border; yy = np.arange(H)[:, None]
    return (yy >= b[None] - up) & (yy <= b[None] + down)
def third_of_col(x):
    x = np.asarray(x, float); return np.where(x < CX531_PIC - 250, 0, np.where(x > CX531_PIC + 250, 2, 1))
THIRD_NAMES = ["temporal", "central", "nasal"]
def tiles(y1=575, ov=40):
    """(name, x0, y0, w, h, score-column range) per third; rows 0..y1 cover the whole band"""
    a, b = int(CX531_PIC - 250), int(CX531_PIC + 250); out = []
    for k, (c0, c1) in enumerate([(0, a), (a, b), (b, W)]):
        x0 = max(0, c0 - ov); x1 = min(W, c1 + ov); out.append((THIRD_NAMES[k], x0, 0, x1 - x0, y1, (c0, c1)))
    return out
