import os, sys, numpy as np, cv2, json, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,"..","montecarlo_v2"))
import mc2_data as DA
OUT="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/"; REV=OUT+"REVIEW/"; FR=OUT+"frames/"
H1=600; F0=48686; os.environ.setdefault("MC2_VRAM_FRAC","0.36")
# frame split (fixed 2026-12-25). I-frames of the RAW stream sit at 48660, 48720 (GOP 60).
#   T  = the training stack; H1 = held-out, same GOP but later; H2 = held-out from OTHER GOPs (independent compression)
SPLIT=dict(T=[g for g in range(48676,48689) if g!=48683], H1=[48683]+list(range(48690,48720)), H2=list(range(48720,48729))+list(range(48651,48660)))
def frame(g):
    im=cv2.imread(FR+f"g{g}.png",0); assert im is not None,g
    return DA.clean(im,g)
def u8(a): return np.clip(np.nan_to_num(a),0,255).astype(np.uint8)
# 2026-12-25 AMENDMENT: fullrec/f531_border.npy runs through the lashes nasally (~21 px off at x 800-1060, ~60 px at 1060-1240; physics job). Every band / hugger / root / shift rule of this folder uses the traced contact line.
if os.path.exists(OUT+"contact.npy") and os.environ.get("OLD_BORDER")!="1": DA.border531=lambda: np.load(OUT+"contact.npy").astype(np.float64)
