"""Mark GPU_UNITY_WINDOW 'UNITY WINDOW OVER' and release TOOLS/GPU_LOCK (only if it is ours). Usage: python release_lock.py '<note>'"""
import os, sys, time
L = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; W = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"; TAG = "two-eye agent"
open(W, "w").write("UNITY WINDOW OVER %s (%s: %s)\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), TAG, sys.argv[1] if len(sys.argv) > 1 else ""))
try:
    if TAG in open(L).read(): os.remove(L); print("released")
    else: print("lock not ours:", open(L).read())
except FileNotFoundError: print("no lock")
