"""RIGHT_EYE_FIX step 3: raw-frame montage of the disagreements found by rf01_verify.py.
Each tile = the frame s90 actually decoded (quarter scale, raw pixels). Title: v1 (s90) blink flag | v2 (true index) flag.
Row block A: v1 said BLINK, v2 says OPEN (open frames v1 DROPPED); block B: v1 said OPEN, v2 says BLINK (blinks v1 KEPT).
usage: python rf03_montage.py <subject> <eye> [n per block]  -> FINALFIX/RIGHT_EYE_FIX/montage_<sub>_<eye>.png"""
import sys, numpy as np, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/FINALFIX/RIGHT_EYE_FIX"
sub, eye = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
z = np.load("%s/verify_%s_%s_frames.npz" % (OUT, sub, eye))
def tile(i):
    g = cv2.cvtColor(z['img'][i], cv2.COLOR_GRAY2BGR); h, w = g.shape[:2]
    bar = np.zeros((44, w, 3), np.uint8)
    cv2.putText(bar, "%s  frame %d (v1 looked up %d)" % (z['block'][i], z['fr_true'][i], z['fr_s90'][i]), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(bar, "v1: %s" % ("BLINK" if z['blink_s90'][i] else "open"), (4, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255) if z['blink_s90'][i] else (0, 200, 0), 2)
    cv2.putText(bar, "v2: %s" % ("BLINK" if z['blink_true'][i] else "open"), (150, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255) if z['blink_true'][i] else (0, 200, 0), 2)
    return np.vstack([bar, g])
A = [i for i in range(len(z['img'])) if z['blink_s90'][i] and not z['blink_true'][i]][:N]
B = [i for i in range(len(z['img'])) if z['blink_true'][i] and not z['blink_s90'][i]][:N]
rows = []
for lab, S in (("A: v1 flagged BLINK and DROPPED these frames - v2 index says open", A), ("B: v1 flagged OPEN and KEPT these frames - v2 index says blink", B)):
    T = [tile(i) for i in S]; T += [np.zeros_like(T[0])] * ((-len(T)) % 4)
    hdr = np.full((36, T[0].shape[1] * 4, 3), 40, np.uint8); cv2.putText(hdr, "%s %s  %s" % (sub, eye, lab), (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
    rows.append(hdr); rows += [np.hstack(T[k:k + 4]) for k in range(0, len(T), 4)]
im = np.vstack(rows); cv2.imwrite("%s/montage_%s_%s.png" % (OUT, sub, eye), im); print(im.shape, len(A), len(B))
