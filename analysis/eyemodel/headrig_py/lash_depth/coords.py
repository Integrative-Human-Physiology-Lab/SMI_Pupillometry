"""Coordinate conventions (checked 2026-12-22). PICTURE px = the active picture area of the 1920x1080 Cloner video, columns
x0 .. x0+1451, y unchanged; x0 MEASURED per clip (first column whose max over 30 frames > 40). All BN_070622 LEFT clips: x0 = 235.
Used in picture px: geom_bn (W 1451, screen x = W-1-px), frames/*.npz (crop 0,0), *_lidBorder.npy, the lash job's lidX/lidY and
frames.json, the Unity agent's shadowq masks, every px field of BN_lashes_3d*.json. FULL-FRAME px: the limbus calibration npz
(limbus_x), s90border parabolas, GUI_RECORDS (incl. lash_shadow_pairs.json), and every GUI-format pair export
(auto_pairs_*, suggested_pairs_*: written with "coords": "full_frame_px")."""
import cv2, numpy as np, functools
@functools.lru_cache(None)
def picture_offset(video_path, nframes=30):
    cap = cv2.VideoCapture(video_path); acc = None
    for _ in range(nframes):
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); acc = g if acc is None else np.maximum(acc, g)
    cap.release(); cols = np.where(acc.max(0) > 40)[0]; return int(cols.min()), 0
def pic_to_full(pairs, off):
    return [[round(float(lx) + off[0], 2), round(float(ly) + off[1], 2), round(float(sx) + off[0], 2), round(float(sy) + off[1], 2)] for lx, ly, sx, sy in pairs]
def full_to_pic(pairs, off):
    return [[float(lx) - off[0], float(ly) - off[1], float(sx) - off[0], float(sy) - off[1]] for lx, ly, sx, sy in pairs]
