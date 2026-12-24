"""Shared GPU lock D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK (exclusive create; wait while another agent holds it or while free VRAM
< 3 GB; removed at exit). Name: montecarlo (LASH_MATCH/montecarlo agent)."""
import os, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; NAME = "montecarlo (LASH_MATCH/montecarlo agent)"
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
WINDOW = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
def window_open():
    """coordinator rule (2026-12-23 21:53): while GPU_UNITY_WINDOW does not say 'UNITY WINDOW OVER', no CUDA at all"""
    try: t = open(WINDOW).read().strip()
    except OSError: return False
    return not t.upper().startswith("UNITY WINDOW OVER")      # the file STARTS with the verdict; an OPEN notice may quote the phrase
def acquire():
    """take the lock; create the CUDA context only AFTER the lock (torch.cuda is not touched before); cap the job at 2 GB VRAM"""
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("-1",): print("no GPU visible: running on CPU, no lock", flush=True); return
    while window_open():
        print(f"{time.strftime('%X')} Unity window open: no CUDA", flush=True); time.sleep(60)
    while True:
        if not os.path.exists(LOCK) and free_mb() >= 3072:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{NAME} pid {os.getpid()} {datetime.datetime.now()}\n".encode()); os.close(fd)
                atexit.register(release)
                if window_open(): release(); continue
                import torch; torch.cuda.set_per_process_memory_fraction(min(1.0, 2048 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20)))
                print("GPU lock taken (VRAM cap 2 GB)", flush=True); return
            except FileExistsError: pass
        held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
        if int(time.time()) % 60 < 3: print(f"{time.strftime('%X')} waiting for GPU: lock '{held}'", flush=True)
        time.sleep(2)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass
