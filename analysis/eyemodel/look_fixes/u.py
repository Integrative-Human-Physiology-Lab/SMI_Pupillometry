"""Live channel helper (lock held by take_lock.py for the whole Unity window).
u.py '<json list of [cmd, args...]>'   |   u.py shot <name>  (screenshot game -> look_fixes_work/<name>.png + pupil/limbus numbers)"""
import sys, json, shutil, time
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit/unity")
import live
W = "D:/Komisaruk_Lab/Iris Study/UNITY_HELP/look_fixes_work/"; L = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/_live/"
if sys.argv[1] == "shot":
    time.sleep(0.6); r = live.send([["screenshot", "game"]], tag="look"); print(r["message"]); shutil.copy(L + "game.png", W + sys.argv[2] + ".png")
    import numpy as np, cv2; u = cv2.imread(W + sys.argv[2] + ".png", 0).astype(float)
    print("pupil p5/50/95", np.percentile(u[560:640, 820:1000], [5, 50, 95]).round(1), " upper", np.percentile(u[420:480, 850:1000], [5, 50, 95]).round(1))
else:
    r = live.send(json.loads(sys.argv[1]), tag="look"); print("ok" if r["ok"] else "FAILED"); print(r["message"][:6000])
