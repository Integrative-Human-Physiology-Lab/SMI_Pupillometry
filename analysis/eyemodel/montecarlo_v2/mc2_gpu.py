"""GPU discipline for montecarlo_v2 (coordinator rules 2026-12-24, after two Unity D3D12 crashes):
  - Unity and CUDA never at the same time: no CUDA while TOOLS/GPU_UNITY_WINDOW does not start with 'UNITY WINDOW OVER';
  - take TOOLS/GPU_LOCK (exclusive create) BEFORE torch touches CUDA (CUDA_VISIBLE_DEVICES=-1 until then; "" does not hide the GPU
    on Windows);
  - cap the process at ~2 GB (set_per_process_memory_fraction(0.25)); need >= 2.5 GB free before each batch (guard());
  - between(): if the Unity window opens, synchronise, release and exit."""
import os, sys, time, atexit, subprocess, datetime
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
    code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h); return (not ok) or code.value == 259
def acquire(tag=""):
    """SHARED REGISTRY (coordinator 2026-12-24 evening, while GPU_UNITY_WINDOW says OVER): up to 3 concurrent GPU jobs, each <= 0.37 of
    the card (~3 GB), keep >= 1.5 GB free: append our line to TOOLS/GPU_LOCK, remove it on exit; never while the Unity window is open"""
    global _held
    n = 0
    while True:
        L = [l for l in _lines() if _pid_alive(l)]
        if not window_open() and len(L) < MAX_JOBS and free_mb() - NEED >= KEEP_FREE:
            line = f"{NAME} {tag} pid {os.getpid()} {datetime.datetime.now()}"
            with open(LOCK, "a") as f: f.write(line + "\n")
            if window_open(): release(); raise SystemExit(3)
            _held = True; atexit.register(release); os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["MC2_GPU_HELD"] = "1"
            import torch; torch.cuda.set_per_process_memory_fraction(FRAC)
            print(f"{time.strftime('%X')} GPU registry: joined ({tag}); jobs now {len(L) + 1}; VRAM cap {FRAC}", flush=True); return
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
    try:
        L = _lines(); keep = [l for l in L if f"pid {os.getpid()} " not in l + " "]
        if len(keep) != len(L):
            if keep: open(LOCK, "w").write("\n".join(keep) + "\n")
            else: os.remove(LOCK)
    except OSError: pass
