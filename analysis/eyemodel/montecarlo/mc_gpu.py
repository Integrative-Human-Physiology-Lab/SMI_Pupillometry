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
                import torch; torch.cuda.set_per_process_memory_fraction(0.25)      # hard cap ~2 GB on the 8 GB display GPU
                print("GPU lock taken (VRAM cap: memory fraction 0.25)", flush=True); return
            except FileExistsError: pass
        held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
        if int(time.time()) % 60 < 3: print(f"{time.strftime('%X')} waiting for GPU: lock '{held}'", flush=True)
        time.sleep(2)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass

def guard(tag="", min_free_mb=2560, log=None):
    """call between rounds: empty the cache, log this round's PEAK allocated VRAM, and back off while the GPU has < 2.5 GB free
    (coordinator rule 2026-12-23 22:3x). Returns the round's peak in MiB."""
    import torch
    if not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "-1": return 0.0
    peak = torch.cuda.max_memory_allocated() / 2 ** 20; torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    while True:
        free = torch.cuda.mem_get_info()[0] / 2 ** 20
        if free >= min_free_mb: break
        msg = f"{time.strftime('%X')} VRAM guard {tag}: only {free:.0f} MiB free (< {min_free_mb}); backing off 20 s"
        (log or print)(msg); time.sleep(20); torch.cuda.empty_cache()
    return peak
