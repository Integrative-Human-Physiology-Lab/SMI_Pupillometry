"""montecarlo_v2 t9fix SHIM for T9's gpu_lock: same calls (acquire / cap / guard / between / release / _held), mapped onto the SHARED
REGISTRY of mc2_gpu (coordinator 2026-12-24 evening: up to 3 jobs, <= 0.37 of VRAM each, >= 1.5 GB free, never with Unity open).
Only for the t9fix copies of the T9 evaluators; the T9 originals keep their own exclusive lock."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mc2_gpu as _G
_held = False
def acquire(name=""):
    global _held
    if _held: return                         # cl_tomo acquires again on import: one registry line per process
    _G.acquire("T9 eval (t9fix) " + name); _held = True
def cap(*a, **k): pass                       # the registry already set the per-process fraction
def guard(mb=0, tag=""): _G.guard(tag)
def between(): _G.between()
def release(): _G.release()
def free_mb(): return _G.free_mb()
def window_open(): return _G.window_open()
