"""Shared GPU lock D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK (exclusive create; wait while held or while free VRAM < 3 GB; removed at exit)."""
import os, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def acquire(name="blur_model (LASH_MATCH/blur_model agent)"):
    while True:
        if not os.path.exists(LOCK) and free_mb() >= 3072:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{name} {datetime.datetime.now()}\n".encode()); os.close(fd)
                atexit.register(release); print("GPU lock taken", flush=True); return
            except FileExistsError: pass
        held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
        print(f"{time.strftime('%X')} waiting for GPU: lock '{held}', free {free_mb()} MiB", flush=True); time.sleep(30)
def release():
    try:
        if os.path.exists(LOCK) and "blur_model" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass
