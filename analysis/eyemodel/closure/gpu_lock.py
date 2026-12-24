"""Shared GPU lock D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK (exclusive create; removed at exit).
Rules (coordinator, 2026-12-23 after two Unity D3D12 device removals): wait while TOOLS/GPU_UNITY_WINDOW says OPEN, while the lock
is held, or while free VRAM < 3 GB; NO CUDA context before the lock is taken (callers import torch-CUDA code only after acquire);
<= 2 GB VRAM for this process (set_per_process_memory_fraction after acquire); short kernel launches."""
import os, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; WINDOW = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
_held = False
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def window_open():
    try: return os.path.exists(WINDOW) and open(WINDOW).read().strip().upper().startswith("OPEN")
    except OSError: return True
def acquire(name="closure (LASH_MATCH/closure agent)"):
    global _held
    if _held: return
    k = 0
    while True:
        if not window_open() and not os.path.exists(LOCK) and free_mb() >= 3072:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{name} {datetime.datetime.now()}\n".encode()); os.close(fd)
                atexit.register(release); _held = True; print("GPU lock taken", flush=True)
                import torch; torch.cuda.set_per_process_memory_fraction(2048 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20)); return
            except FileExistsError: pass
        if k % 20 == 0:
            held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
            print(f"{time.strftime('%X')} waiting for GPU: unity window {'OPEN' if window_open() else 'closed'}, lock '{held}', free {free_mb()} MiB", flush=True)
        k += 1; time.sleep(3)
def release():
    try:
        if os.path.exists(LOCK) and "closure" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass
