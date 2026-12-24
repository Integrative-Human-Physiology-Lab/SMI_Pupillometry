"""Sequential RAW read (read-only; no seeking: Cloner H.264 seeks are unreliable) of global frames g0..g1 of BN_070622 LEFT.
Saves picture-cropped (full px - 235) grey frames to LASH_MATCH/montecarlo_v2/frames/g<g>.png and checks raw 48686 against
LASH_MATCH/BN_f531_raw_frame.png. usage: mc2_grab.py g0 g1 [g0 g1 ...]"""
import sys, os, numpy as np, cv2
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = [RAW + "LEFT_BN_070622V0215_20780207_165810.mp4", RAW + "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]; N0 = 49380; OFF, W = 235, 1451
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/frames/"
def main():
    a = list(map(int, sys.argv[1:])); want = set()
    for i in range(0, len(a), 2): want |= set(range(a[i], a[i + 1] + 1))
    for part in (0, 1):
        ws = sorted(g - part * N0 for g in want if (g >= N0) == bool(part))
        if not ws: continue
        cap = cv2.VideoCapture(PARTS[part]); f = 0; last = max(ws); S = set(ws)
        while f <= last:
            ok = cap.grab()
            if not ok: break
            if f in S:
                ok, im = cap.retrieve(); g = im[:, :, 1] if im.ndim == 3 else im
                cv2.imwrite(OUT + f"g{f + part * N0}.png", g[:, OFF:OFF + W])
            f += 1
        cap.release()
    ref = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0)
    if 48686 in want and ref is not None:
        for g in sorted(want):
            im = cv2.imread(OUT + f"g{g}.png", 0)
            if im is not None and im.shape == ref.shape: print(g, "mean |diff| vs BN_f531_raw_frame %.2f" % np.abs(im.astype(float) - ref).mean())
if __name__ == "__main__": main()
