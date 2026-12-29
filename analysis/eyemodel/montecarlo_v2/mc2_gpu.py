"""GPU discipline for montecarlo_v2 (coordinator rules 2026-12-24, after two Unity D3D12 crashes):
  - Unity and CUDA never at the same time: no CUDA while TOOLS/GPU_UNITY_WINDOW does not start with 'UNITY WINDOW OVER';
  - take TOOLS/GPU_LOCK (exclusive create) BEFORE torch touches CUDA (CUDA_VISIBLE_DEVICES=-1 until then; "" does not hide the GPU
    on Windows);
  - cap the process at ~2 GB (set_per_process_memory_fraction(0.25)); need >= 2.5 GB free before each batch (guard());
  - between(): if the Unity window opens, synchronise, release and exit."""
import os, sys, time, atexit, subprocess, datetime, contextlib
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; WIN = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
NAME = "montecarlo_v2 (LASH_MATCH/montecarlo_v2 agent)"; MIN_FREE = 2560
if "MC2_GPU_HELD" not in os.environ: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in ("TEMP", "TMP", "TORCH_HOME", "TORCH_EXTENSIONS_DIR"): os.environ[k] = "D:/Komisaruk_Lab/IS_TOOLS/_cache/" + ("torch_ext" if k == "TORCH_EXTENSIONS_DIR" else "")
_held = False
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def window_open():
    try: return not open(WIN).read().strip().upper().startswith("UNITY WINDOW OVER")
    except OSError: return False
MAX_JOBS = int(os.environ.get("MC2_MAX_JOBS", "3")); KEEP_FREE = 1536; FRAC = float(os.environ.get("MC2_VRAM_FRAC", "0.37")); NEED = int(FRAC * 8192)
def _lines():
    try: return [l for l in open(LOCK).read().splitlines() if l.strip()]
    except OSError: return []
def _pid_alive(line):
    import re
    m = re.search(r"pid (\d+)", line)
    if not m: return True
    import ctypes                                              # Windows: OpenProcess + GetExitCodeProcess (STILL_ACTIVE = 259)
    k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, int(m.group(1)))
    if not h: return False
    code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); t = [ctypes.c_ulonglong() for _ in range(4)]; got = k.GetProcessTimes(h, *[ctypes.byref(v) for v in t]); k.CloseHandle(h)
    w = re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)              # 2026-12-28: Windows reuses process numbers; a process born after its line was written is another one
    if got and w and t[0].value / 1e7 - 11644473600 > datetime.datetime.fromisoformat(w.group(1)).timestamp() + 5: return False
    return (not ok) or code.value == 259
@contextlib.contextmanager
def _mutex(wait=20.):
    """ATOMIC registry edits (2026-12-25, two jobs had joined 16 ms apart): GPU_LOCK.mutex is created exclusively, held for milliseconds.
    Yields False if it could not be had in time; one older than 30 s belongs to a killed process and is removed."""
    p = LOCK + ".mutex"; t0 = time.time(); got = False
    while not got and time.time() - t0 < wait:
        try: os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); got = True
        except OSError:                                        # exists, or Windows is still deleting it
            try:
                if time.time() - os.path.getmtime(p) > 30: os.remove(p)
            except OSError: pass
            time.sleep(0.02)
    try: yield got
    finally:
        for _ in range(100 if got else 0):
            try: os.remove(p); break
            except FileNotFoundError: break
            except OSError: time.sleep(0.02)
def _join(line):
    """re-count under the mutex and append only if a slot is still free; returns the job count, or 0 = back out"""
    with _mutex() as got:
        if not got: return 0
        n = len([l for l in _lines() if _pid_alive(l)])
        if n >= MAX_JOBS or window_open(): return 0
        with open(LOCK, "a") as f: f.write(line + "\n")
        return n + 1
def acquire(tag=""):
    """SHARED REGISTRY (coordinator 2026-12-24 evening, while GPU_UNITY_WINDOW says OVER): up to 3 concurrent GPU jobs, each <= 0.37 of
    the card (~3 GB), keep >= 1.5 GB free: append our line to TOOLS/GPU_LOCK, remove it on exit; never while the Unity window is open"""
    global _held
    n = 0
    while True:
        L = [l for l in _lines() if _pid_alive(l)]
        if not window_open() and len(L) < MAX_JOBS and free_mb() - NEED >= KEEP_FREE:
            line = f"{NAME} {tag} pid {os.getpid()} {datetime.datetime.now()}"
            now = _join(line)
            if not now: time.sleep(0.5); continue
            if window_open(): release(); raise SystemExit(3)
            _held = True; atexit.register(release); os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["MC2_GPU_HELD"] = "1"
            import torch; torch.cuda.set_per_process_memory_fraction(FRAC)
            print(f"{time.strftime('%X')} GPU registry: joined ({tag}); jobs now {now}; VRAM cap {FRAC}", flush=True); return
        if n % 120 == 0:
            print(f"{time.strftime('%X')} waiting for GPU: {len(L)} jobs, free {free_mb()} MiB, unity window {'OPEN' if window_open() else 'over'}", flush=True)
        n += 1; time.sleep(0.5)
def guard(tag=""):
    import torch
    torch.cuda.synchronize(); torch.cuda.empty_cache(); between()
    while free_mb() + torch.cuda.memory_reserved() / 2 ** 20 < KEEP_FREE + 512:     # >= 2.5 GB free counting what we may still use
        print(f"{time.strftime('%X')} guard {tag}: free {free_mb()} MiB; waiting", flush=True); time.sleep(10); between()
def between():
    if _held and window_open():
        import torch
        torch.cuda.synchronize(); print(f"{time.strftime('%X')} Unity window OPEN: stopping", flush=True); release(); os._exit(3)
def release():
    """remove OUR line from the registry (other jobs' lines stay); delete the file if it is then empty"""
    with _mutex(5.):                                           # without the mutex after 5 s: still remove our line, as before
        try:
            L = _lines(); keep = [l for l in L if f"pid {os.getpid()} " not in l + " "]
            if len(keep) != len(L):
                if keep: open(LOCK, "w").write("\n".join(keep) + "\n")
                else: os.remove(LOCK)
        except OSError: pass
