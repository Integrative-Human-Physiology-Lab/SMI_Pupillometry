"""Shared GPU lock D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK (exclusive create; wait while held; removed at exit, only if ours).
HARD RULES (coordinator, 2026-12-23, after the 20:58 and 21:39 Unity D3D12 device removals):
  - no GPU work while TOOLS/GPU_UNITY_WINDOW says 'OPEN';
  - only the lock holder may create a CUDA context: scripts call acquire() BEFORE importing anything that touches CUDA
    (waiting processes have no context); CUDA_VISIBLE_DEVICES=-1 until the lock is ours;
  - refuse to start below 2.5 GB free VRAM; cap the process at ~2 GB (set_per_process_memory_fraction); guard() before big allocs;
  - between(): called between small batches; if the Unity window opens, the job synchronises, releases the lock and EXITS
    (no idle context is kept)."""
import os, sys, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; WIN = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
TAG = "T9 cuda_tools"; MIN_FREE = 2560; CAP_MB = 2048; _held = False
if not _held and "CUDA_VISIBLE_DEVICES" not in os.environ: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"    # no context before the lock ("" does not hide the GPU on Windows)
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def total_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]).decode().split()[0])
def window_open():
    try: return open(WIN).read().strip().upper().startswith("OPEN")
    except OSError: return False
def acquire(name=""):
    global _held
    if _held: return
    n = 0
    while True:
        if not os.path.exists(LOCK) and not window_open() and free_mb() >= MIN_FREE:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{TAG} {name} pid {os.getpid()} {datetime.datetime.now()}\n".encode()); os.close(fd)
                if window_open(): os.remove(LOCK); raise FileExistsError
                _held = True; atexit.register(release); os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                print(f"{time.strftime('%X')} GPU lock taken", flush=True); return
            except FileExistsError: pass
        if n % 60 == 0:
            held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
            print(f"{time.strftime('%X')} waiting for GPU: lock '{held}', unity window {'OPEN' if window_open() else 'closed'}", flush=True)
        n += 1; time.sleep(1)
def cap():
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_MB / total_mb()))
def guard(need_mb, what=""):
    """wait until free VRAM leaves >= 2.5 GB minus our cap after an allocation of need_mb"""
    f = free_mb()
    while f - need_mb < MIN_FREE - CAP_MB:
        print(f"{time.strftime('%X')} guard {what}: free {f} MiB, need {need_mb}; waiting", flush=True); time.sleep(10); f = free_mb()
def between():
    if window_open():
        import torch
        torch.cuda.synchronize(); print(f"{time.strftime('%X')} Unity window OPEN: stopping (partial work discarded)", flush=True)
        release(); os._exit(3)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass
