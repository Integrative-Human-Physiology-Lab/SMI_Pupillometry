"""GPU discipline for lash_synth: a copy of shader_render/sr_gpu.py (itself a copy of montecarlo_v2/mc2_gpu.py), own lock name.
  - Unity and CUDA never at the same time: no CUDA while TOOLS/GPU_UNITY_WINDOW does not start with 'UNITY WINDOW OVER';
  - take TOOLS/GPU_LOCK (exclusive create) BEFORE torch touches CUDA (CUDA_VISIBLE_DEVICES=-1 until then; "" does not hide the GPU
    on Windows);
  - cap the process at ~2 GB (set_per_process_memory_fraction(0.25)); need >= 2.5 GB free before each batch (guard());
  - between(): if the Unity window opens, synchronise, release and exit."""
import os, sys, time, atexit, subprocess, datetime
LOCK = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; WIN = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"
NAME = "lash_synth (LASH_SYNTH agent)"; MIN_FREE = 2560
NOLOCK = os.environ.get("LS_NO_LOCK") == "1"            # off-site runs (Kaggle): no shared GPU, no lock
if "LS_GPU_HELD" not in os.environ and not NOLOCK: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in (() if os.environ.get("LS_NO_LOCK") == "1" else ("TEMP", "TMP", "TORCH_HOME", "TORCH_EXTENSIONS_DIR")): os.environ[k] = "D:/Komisaruk_Lab/IS_TOOLS/_cache/" + ("torch_ext" if k == "TORCH_EXTENSIONS_DIR" else "")
_held = False
def free_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
def window_open():
    try: return not open(WIN).read().strip().upper().startswith("UNITY WINDOW OVER")
    except OSError: return False
def acquire(tag=""):
    global _held
    if _held: return                      # already held by this process (batch driver)
    n = 0
    while True:
        if not window_open() and not os.path.exists(LOCK) and free_mb() >= MIN_FREE:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{NAME} {tag} pid {os.getpid()} {datetime.datetime.now()}\n".encode()); os.close(fd)
                if window_open(): os.remove(LOCK); raise FileExistsError
                _held = True; atexit.register(release); os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["LS_GPU_HELD"] = "1"
                import torch; torch.cuda.set_per_process_memory_fraction(0.25)
                print(f"{time.strftime('%X')} GPU lock taken ({tag}); VRAM cap 0.25", flush=True); return
            except FileExistsError: pass
        if n % 120 == 0:
            held = open(LOCK).read().strip() if os.path.exists(LOCK) else ""
            print(f"{time.strftime('%X')} waiting for GPU: lock '{held}', unity window {'OPEN' if window_open() else 'over'}", flush=True)
        n += 1; time.sleep(0.5)
def guard(tag=""):
    import torch
    torch.cuda.synchronize(); torch.cuda.empty_cache(); between()
    while free_mb() + torch.cuda.memory_reserved() / 2 ** 20 < MIN_FREE:     # >= 2.5 GB free counting what we may still use
        print(f"{time.strftime('%X')} guard {tag}: free {free_mb()} MiB; waiting", flush=True); time.sleep(10); between()
def between():
    if _held and not NOLOCK and window_open():
        import torch
        torch.cuda.synchronize(); print(f"{time.strftime('%X')} Unity window OPEN: stopping", flush=True); release(); os._exit(3)
def release():
    try:
        if os.path.exists(LOCK) and f"pid {os.getpid()}" in open(LOCK).read(): os.remove(LOCK)
    except OSError: pass

