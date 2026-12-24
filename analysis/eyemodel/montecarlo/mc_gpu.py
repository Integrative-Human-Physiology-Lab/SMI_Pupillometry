"""Shared GPU lock D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK (exclusive create; wait while another agent holds it or while free VRAM
< 3 GB; removed at exit). Name: montecarlo (LASH_MATCH/montecarlo agent)."""
import os, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; NAME = "montecarlo (LASH_MATCH/montecarlo agent)"
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def acquire():
    import torch
    if not torch.cuda.is_available(): print("no GPU visible: running on CPU, no lock", flush=True); return
    while True:
        if not os.path.exists(LOCK) and free_mb() >= 3072:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{NAME} pid {os.getpid()} {datetime.datetime.now()}\n".encode()); os.close(fd)
                atexit.register(release); print("GPU lock taken", flush=True); return
            except FileExistsError: pass
        held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
        print(f"{time.strftime('%X')} waiting for GPU: lock '{held}', free {free_mb()} MiB", flush=True); time.sleep(30)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass
