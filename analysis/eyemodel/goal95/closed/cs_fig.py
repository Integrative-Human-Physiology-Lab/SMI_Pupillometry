"""x-panel figure: raw | model | residual (grey, x1.5) + projected strands. CPU numpy only. usage: cs_fig.py PREDNPZ FRAME x0,x1,y0,y1 SCALE OUT [STRANDS_NPZ]"""
import sys, numpy as np, cv2
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; z = np.load(O + "frames.npz"); g = int(sys.argv[2]); x0, x1, y0, y1 = map(int, sys.argv[3].split(",")); s = int(sys.argv[4]); i = list(z["g"]).index(g); o = z["I"][i]; m = z["M"][i]; p = np.load(O + sys.argv[1])[str(g)]
up = lambda a: cv2.resize(np.clip(a[y0:y1, x0:x1], 0, 255).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); hp = lambda a: 128 + 4 * (a - cv2.GaussianBlur(a, (0, 0), 6))
P = [up(o * 1.6), up(p * 1.6), up(128 + 4 * (o - p) * m), up(hp(o)), up(hp(p))]; ax = 0 if (x1 - x0) > 2 * (y1 - y0) else 1; cv2.imwrite(O + sys.argv[5], np.concatenate(P, ax))
