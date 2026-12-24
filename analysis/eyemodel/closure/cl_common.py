"""Shared paths and helpers for the closure-based 3D lash reconstruction (BN_070622 LEFT).
Data: RAW read-only, decoded SEQUENTIALLY (cv2 seeks unreliable on the Cloner H.264). Outputs on D: only."""
import os
CACHE = "D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/"
for k in ("TEMP", "TMP", "TORCH_HOME", "HF_HOME"):
    os.environ[k] = CACHE
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = ["LEFT_BN_070622V0215_20780207_165810.mp4", "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]
PART_N = [49380, 24119]
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"
FULLREC = LM + "fullrec/"
DET = LM + "detector/"
OUT = LM + "closure/"
PIC_X0 = 235          # picture px = full px - 235 (this eye)
FPS = 30.0
os.makedirs(OUT, exist_ok=True); os.makedirs(OUT + "_scratch", exist_ok=True)

def part_local(g):
    return (0, g) if g < PART_N[0] else (1, g - PART_N[0])

def read_range(g0, g1, crop=None):
    """Yield (g, grey full-res frame) for global frames g0..g1-1, decoding sequentially from the start of the part."""
    import cv2
    p, l0 = part_local(g0); p1, l1 = part_local(g1 - 1)
    assert p == p1, "range must lie in one part"
    cap = cv2.VideoCapture(RAW + PARTS[p]); k = 0
    while k <= l1:
        ok = cap.grab() if k < l0 else None
        if k < l0:
            if not ok: break
            k += 1; continue
        ok, im = cap.read()
        if not ok: break
        gr = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if crop is not None: gr = gr[crop]
        yield (k + (PART_N[0] if p else 0)), gr
        k += 1
    cap.release()
