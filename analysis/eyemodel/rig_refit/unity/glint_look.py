"""Saturated glint footprint (grey >= 250 within 40 px of the glint) in a Unity screenshot vs the real f531 (824 / 368 px)."""
import sys, json, cv2, numpy as np
A = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json")); g = cv2.imread(sys.argv[1], 0)
for k, real in (("T", 824), ("N", 368)):
    x, y = (int(round(v)) for v in A["observed_unity_px"][k]); w = g[y - 40:y + 41, x - 40:x + 41]
    print(k, "saturated px", int((w >= 250).sum()), "real", real, "peak", int(w.max()))
