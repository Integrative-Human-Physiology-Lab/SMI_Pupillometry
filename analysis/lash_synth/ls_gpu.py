"""GPU discipline for lash_synth (coordinator rules, 2026-12-24 evening: the card is SHARED with montecarlo_v2).
  - TOOLS/GPU_LOCK is a shared REGISTRY: append one line for this process, remove it when done (atexit);
  - Unity and CUDA never together: no CUDA while TOOLS/GPU_UNITY_WINDOW does not start with 'UNITY WINDOW OVER';
    between(): if the window opens, synchronise, deregister and exit;
  - this job <= 3 GB (set_per_process_memory_fraction(0.37) of 8 GB); the card total <= 6.5 GB: launch only when free VRAM >= 1.5 GB
    and used + 3 GB <= 6.5 GB;
  - CUDA_VISIBLE_DEVICES=-1 until registered ("" does not hide the GPU on Windows).
  LS_NO_LOCK=1: off-site runs (Kaggle), no registry."""
import os, sys, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; WIN = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
NAME = "lash_synth (LASH_SYNTH agent)"; MIN_FREE = 1536; MY_MAX = 3072; CARD_MAX = 6656; FRAC = 0.37
NOLOCK = os.environ.get("LS_NO_LOCK") == "1"
if "LS_GPU_HELD" not in os.environ and not NOLOCK: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in (() if NOLOCK else ("TEMP", "TMP", "TORCH_HOME", "TORCH_EXTENSIONS_DIR")): os.environ[k] = "D:/Komisaruk_Lab/IS_TOOLS/_cache/" + ("torch_ext" if k == "TORCH_EXTENSIONS_DIR" else "")
_held = False; _line = None
def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"]).decode().split(",")
    return int(o[0]), int(o[1])
def free_mb(): return vram()[1]
def window_open():
    try: return not open(WIN).read().strip().upper().startswith("UNITY WINDOW OVER")
    except OSError: return False
def _deregister():
    global _line
    if _line is None: return
    for _ in range(5):
        try:
            L = open(LOCK).read().splitlines() if os.path.exists(LOCK) else []
            keep = [x for x in L if x.strip() and x.strip() != _line.strip()]
            with open(LOCK, "w") as f: f.write("".join(k + "\n" for k in keep))
            _line = None; return
        except OSError: time.sleep(0.2)
def acquire(tag=""):
    global _held, _line
    if _held or NOLOCK: return
    n = 0
    while True:
        used, free = vram()
        if not window_open() and free >= MIN_FREE and used + MY_MAX <= CARD_MAX:
            _line = f"{NAME} {tag} pid {os.getpid()} {datetime.datetime.now()} (<= 3 GB)"
            with open(LOCK, "a") as f: f.write(_line + "\n")
            if window_open(): _deregister(); time.sleep(5); continue
            _held = True; atexit.register(release); os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["LS_GPU_HELD"] = "1"
            import torch; torch.cuda.set_per_process_memory_fraction(FRAC)
            print(f"{time.strftime('%X')} GPU registered ({tag}); VRAM cap {FRAC} (used {used} MiB, free {free} MiB)", flush=True); return
        if n % 12 == 0:
            print(f"{time.strftime('%X')} waiting: used {used} MiB free {free} MiB, unity window {'OPEN' if window_open() else 'over'}", flush=True)
        n += 1; time.sleep(5)
def guard(tag=""):
    between()
def between():
    if _held and not NOLOCK and window_open():
        import torch
        torch.cuda.synchronize(); print(f"{time.strftime('%X')} Unity window OPEN: stopping", flush=True); release(); os._exit(3)
def release():
    _deregister()
