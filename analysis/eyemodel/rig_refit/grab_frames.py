"""Read specific global frames of a recording (sequential decode, read-only); returns {g: picture-area grey image (flipped for RIGHT)}"""
import numpy as np, cv2
from sessions import REC
def grab(rid, gs):
    side, subj, parts = REC[rid]; gs = sorted(set(int(g) for g in gs)); out = {}; g0 = 0
    for vid, cal, n in parts:
        need = [g for g in gs if g0 <= g < g0 + n]
        if need:
            cap = cv2.VideoCapture(vid); k = 0; last = max(need)
            while g0 + k <= last:
                if not cap.grab(): break
                if g0 + k in need:
                    ok, fr = cap.retrieve(); gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                    if side == "R": gr = gr[:, ::-1]
                    out[g0 + k] = np.ascontiguousarray(gr[:, 235:1686])
                k += 1
            cap.release()
        g0 += n
    return out
