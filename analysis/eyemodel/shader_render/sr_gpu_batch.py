"""run several GPU scripts inside ONE hold of TOOLS/GPU_LOCK (fewer lock cycles for the other agents); each script's own
sr_gpu.acquire() becomes a no-op. usage: sr_gpu_batch.py a.py b.py ..."""
import os, sys, runpy, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sr_gpu; sr_gpu.acquire("batch " + " ".join(sys.argv[1:]))
for f in sys.argv[1:]:
    print("=== " + f, flush=True)
    try: runpy.run_path(os.path.join(HERE, f), run_name="__main__")
    except SystemExit: pass
    except Exception: traceback.print_exc()
    sr_gpu.between()
