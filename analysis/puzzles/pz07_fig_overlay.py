"""Puzzle 7: raw-pixel check of every channel on one FINALFIX rest frame per recording.
green = FINALFIX pupil profile (gradient); cyan = registered limbus (pz07_limbreg); red + = glints; yellow line = upper-lid height;
magenta squares = sensor-defect blobs (image-fixed). usage: python pz07_fig_overlay.py <sub>_<EYE> [...] -> PUZZLES/fig/P7_overlay.png"""
import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pz07_limbreg import register
import pz07_collect as C
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/"
TH = np.radians(np.arange(360) + 0.5); tiles = []
for tag in sys.argv[1:]:
    sub, eye = tag.rsplit("_", 1); CH = np.load(OUT + "p7/chan_%s_%s.npy" % (sub, eye), allow_pickle=True).item()
    W = np.load(os.path.join(FF, "FINALFIX_" + eye, "gradient_gated", sub + "_windows.npy"), allow_pickle=True).item()
    cond = max(CH, key=lambda c: np.isfinite(CH[c]['glint'][:, 0]).mean() + np.isfinite(CH[c]['limb_cal'][:, 0]).mean()); ch = CH[cond]; v = W[cond]; b = ch['block']
    L, _ = register(ch['sect'], ch['R0']); i = int(np.argmax(np.isfinite(L).sum(1) + np.isfinite(v['R'][:len(L)]).sum(1)))
    M = json.load(open(os.path.join(C.MAN, sub + ".json"))); Rr = [r for r in M['recordings'] if r['eye'] == eye and any(bb['label_frame'] == b['label_frame'] for bb in r['blocks'])][0]
    fps = Rr['fps']; t = b['label_frame'] / fps + (ch['x'][i] - b['label_s']); p = [q for q in Rr['parts'] if q['first_frame'] <= t * fps < q['first_frame'] + q['frames']][0]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.6f" % (t - p['first_frame'] / fps), "-i", os.path.join(C.RAW, sub, p['file']), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    G = np.frombuffer(raw, np.uint8).reshape(1080, -1); im = cv2.cvtColor(G, cv2.COLOR_GRAY2BGR)
    cx, cy, R = ch['limb_cal'][i]; pcx, pcy = v['C'][i, :2]
    for th, r in zip(TH, v['R'][i]):
        if np.isfinite(r): cv2.circle(im, (int(round(pcx + r * np.cos(th))), int(round(pcy + r * np.sin(th)))), 1, (0, 255, 0), -1)
    for th, r in zip(TH[2::5], L[i][2::5]):
        if np.isfinite(r): cv2.circle(im, (int(round(cx + r * np.cos(th))), int(round(cy + r * np.sin(th)))), 3, (255, 255, 0), -1)
    g = ch['glint'][i]
    for k in (0, 2):
        if np.isfinite(g[k]): cv2.drawMarker(im, (int(g[k]), int(g[k + 1])), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    if np.isfinite(ch['lid'][i]): cv2.line(im, (int(cx - 0.35 * R), int(ch['lid'][i])), (int(cx + 0.35 * R), int(ch['lid'][i])), (0, 255, 255), 2)
    for x, y, _ in C.DEF: cv2.rectangle(im, (int(x) - 9, int(y) - 9), (int(x) + 9, int(y) + 9), (255, 0, 255), 1)
    y0, x0 = int(max(cy - 1.35 * R, 0)), int(max(cx - 1.45 * R, 0)); tile = im[y0:int(cy + 1.35 * R), x0:int(cx + 1.45 * R)]
    tile = cv2.resize(tile, (900, int(900 * tile.shape[0] / tile.shape[1]))); cv2.putText(tile, "%s %s %s x=%.1f s" % (sub, eye, cond, ch['x'][i]), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tiles.append(tile); full = im
hh = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
cv2.imwrite(OUT + "fig/P7_overlay.png", np.hstack(tiles)); cv2.imwrite(OUT + "fig/P7_overlay_fullframe_defects.jpg", cv2.resize(full, (960, 540)))
print("ok")
