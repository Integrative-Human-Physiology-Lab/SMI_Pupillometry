"""the lines that passed the raters' gate, raw x4 beside marked"""
import sys; sys.argv = ["x", "none"]
import importlib.util as u, json, numpy as np, cv2; s = u.spec_from_file_location("ss", "px_streak_search.py"); m = u.module_from_spec(s); s.loader.exec_module(m)
R = [r for r in json.load(open(m.O + "data/streak_gate.json")) if not r["refused"]]; HALF = m.FR.HALF; m.FR.HALF = 0; V = m.FR.clips([r["frame"] for r in R]); pan = []
for r in R:
    im = V[r["frame"]]; P = np.array(r["polyline_raw"]) - [235, 0]; c = P.mean(0); x0, y0 = int(np.clip(c[0] - 90, 0, 1451 - 180)), int(np.clip(c[1] - 70, 0, 1080 - 140)); v = im[y0:y0 + 140, x0:x0 + 180].astype(float); lo, hi = np.percentile(v, [2, 98]); v = cv2.cvtColor(cv2.resize(np.clip((v - lo) / (hi - lo) * 240, 0, 255).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); w = v.copy(); cv2.polylines(w, [((P - [x0, y0] + .5) * 3).astype(int)], False, (0, 230, 255), 1, 16); cv2.putText(v, f"{r['id']} c/n {r['cn']}", (6, 20), 0, .6, (0, 255, 0), 2); pan.append(np.hstack([v, w]))
pan += [pan[0] * 0] * (-len(pan) % 2); cv2.imwrite(m.O + "REVIEW/13a_streak_hits.png", np.vstack([np.hstack(pan[i:i + 2]) for i in range(0, len(pan), 2)]))
