"""One Unity window for the lash Monte Carlo v2 (CPU only; this process never creates a CUDA context).
GPU/Unity rule (coordinator 2026-12-24): Unity and CUDA never at the same time.
  1. wait until TOOLS/GPU_LOCK is free, take it (tag 'montecarlo_v2 UNITY'), write 'OPEN ...' to TOOLS/GPU_UNITY_WINDOW;
  2. launch the Editor on UNITY_VIEW2/unity_eye (-force-d3d12), wait for LiveCommand's state.json;
  3. run the steps given (export, screenshots, lashes ...), copying each picture to the output folder;
  4. close the Editor WITHOUT saving (MC2Export 'quit'), unless --save (step vii, Valentin allows save_scene once checked);
  5. write 'UNITY WINDOW OVER ...', release the lock.
usage: mc2_unity_session.py export|lashes <lashes.json> [--save]"""
import os, sys, json, time, uuid, shutil, subprocess, datetime
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rig_refit", "unity"))
import live
IS = "D:/Komisaruk_Lab/Iris Study/"; LOCK = IS + "TOOLS/GPU_LOCK"; WIN = IS + "TOOLS/GPU_UNITY_WINDOW"
PROJ = IS + "UNITY_VIEW2/unity_eye"; LIVE = IS + "UNITY_VIEW2/_live/"; EXE = "C:/Program Files/Unity 6000.5.1f1/Editor/Unity.exe"
OUT = IS + "LASH_MATCH/montecarlo_v2/unity_export/"; TAG = "montecarlo_v2 UNITY"
def log(*a): print(time.strftime("%X"), *a, flush=True)
def now(): return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def take_lock():
    n = 0
    while True:
        if not os.path.exists(LOCK):
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{TAG} pid {os.getpid()} {datetime.datetime.now()}\n".encode()); os.close(fd); return
            except FileExistsError: pass
        if n % 300 == 0: log("waiting for GPU_LOCK:", open(LOCK).read().strip() if os.path.exists(LOCK) else "")
        n += 1; time.sleep(1)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass

def mc2(cmd, args=(), timeout=600):
    cid = "mc2-" + uuid.uuid4().hex[:8]; tmp = LIVE + "mc2_cmd.json.tmp"
    json.dump({"id": cid, "cmd": cmd, "args": [str(a) for a in args]}, open(tmp, "w")); os.replace(tmp, LIVE + "mc2_cmd.json")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = json.load(open(LIVE + "mc2_result.json"))
            if r.get("id") == cid: return r
        except Exception: pass
        time.sleep(0.5)
    raise RuntimeError("mc2 timeout " + cmd)

def shot(name, w=1451, h=1080):
    r = live.send([["screenshot", "game", w, h]], tag="mc2"); log("screenshot", name, r["ok"], r["message"][:200])
    time.sleep(1.0); shutil.copy(LIVE + "game.png", OUT + name)

def batch_export():
    """headless: -batchmode -nographics (no graphics device), MC2ExportBatch.Run opens the saved scene and exports it; never saves.
    Lock + window notice anyway (conservative)."""
    take_lock()
    try:
        open(WIN, "w").write(f"OPEN {now()} montecarlo_v2 agent: HEADLESS Unity export (-batchmode -nographics, no GPU device; no CUDA until 'UNITY WINDOW OVER')\n")
        lg = IS + "LASH_MATCH/montecarlo_v2/logs/unity_batch_export.log"; env = dict(os.environ, MC2_EXPORT_DIR=OUT.rstrip("/"))
        log("batch export starting"); r = subprocess.run([EXE, "-batchmode", "-nographics", "-projectPath", PROJ, "-executeMethod", "MC2ExportBatch.Run", "-logFile", lg], env=env, timeout=1800)
        log("batch export exit", r.returncode)
        for line in open(lg, errors="replace"):
            if "MC2ExportBatch" in line or "error CS" in line: log(line.strip()[:400])
    finally:
        open(WIN, "w").write(f"UNITY WINDOW OVER {now()} (montecarlo_v2 agent: headless export finished, nothing saved)\n"); release(); log("window OVER, lock released")

def main():
    mode = sys.argv[1]; save = "--save" in sys.argv
    if mode == "batch": return batch_export()
    take_lock()
    proc = None
    try:
        open(WIN, "w").write(f"OPEN {now()} montecarlo_v2 agent: Unity export + screenshots (no CUDA until 'UNITY WINDOW OVER')\n")
        log("lock taken, window OPEN; launching Unity")
        t_launch = time.time()
        proc = subprocess.Popen([EXE, "-projectPath", PROJ, "-force-d3d12"])
        while True:   # LiveCommand writes state.json every few s once the Editor is up
            time.sleep(5)
            if os.path.exists(LIVE + "state.json") and os.path.getmtime(LIVE + "state.json") > t_launch + 2: break
            if proc.poll() is not None: raise RuntimeError("Unity exited early")
            if time.time() - t_launch > 900: raise RuntimeError("Unity did not come up in 15 min")
        log("Editor up"); time.sleep(20)
        r = live.send([["state"], ["rig_refit", "info"], ["cornea", "info"], ["list", "SMI_Head_Rig"]], tag="mc2"); log("info:", r["message"][:6000])
        open(OUT + "unity_info.txt", "w").write(r["message"]); shutil.copy(LIVE + "state.json", OUT + "unity_state.json")
        if mode == "export":
            r = mc2("export", [OUT]); log("export:", r)
            shot("unity_f531_asis.png")
            r = live.send([["lashes", "off"]], tag="mc2"); log("lashes off:", r["message"][:300]); time.sleep(3)
            shot("unity_f531_nolashes.png")
            r = live.send([["lashes", "on"]], tag="mc2"); log("lashes on:", r["message"][:300]); time.sleep(2)
        elif mode == "lashes":
            js = sys.argv[2]
            r = mc2("lashes", [js]); log("lashes:", r)
            r = live.send([["lashes", "off"]], tag="mc2"); time.sleep(3)          # hide the old measured lashes, keep ours
            shot("unity_mc2_lashes.png")
            if save:
                r = live.send([["save_scene"]], tag="mc2"); log("save:", r["message"])
        r = mc2("quit"); log("quit:", r)
        proc.wait(timeout=300)
    finally:
        if proc is not None and proc.poll() is None:
            log("Editor still running after quit: waiting 120 s more");
            try: proc.wait(timeout=120)
            except Exception: log("WARNING: Editor still open; window left OPEN for safety"); release(); return
        open(WIN, "w").write(f"UNITY WINDOW OVER {now()} (montecarlo_v2 agent closed the Editor without saving{' (scene saved by save_scene)' if save else ''})\n")
        release(); log("window OVER, lock released")

if __name__ == "__main__": main()
