"""Run a live-channel render batch under TOOLS/GPU_LOCK: wait while anyone holds it, take it, send, release.
Usage: python gpu.py '<json list of [cmd, args...]>' [copy_game_png_to] [copy_pt_png_to]"""
import os, sys, json, time, shutil, live
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; TAG = "rig_refit/cornea agent"
def run(cmds, timeout=1800):
    t0 = time.time()
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, ("%s %s" % (TAG, time.strftime("%Y-%m-%d %H:%M:%S"))).encode()); os.close(fd); break
        except FileExistsError:
            if time.time() - t0 > timeout: raise RuntimeError("lock busy: " + open(LOCK).read())
            time.sleep(0.5)
    try: return live.send(cmds, timeout=600)
    finally:
        try:
            if TAG in open(LOCK).read(): os.remove(LOCK)
        except FileNotFoundError: pass
if __name__ == "__main__":
    r = run(json.loads(sys.argv[1])); print("ok" if r["ok"] else "FAILED"); print(r["message"][:3000])
    L = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/_live/"
    if len(sys.argv) > 2 and sys.argv[2] != "-": shutil.copy(L + "game.png", sys.argv[2])
    if len(sys.argv) > 3: shutil.copy(L + "pt_shot.png", sys.argv[3])
