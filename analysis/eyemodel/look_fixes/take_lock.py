"""Wait for TOOLS/GPU_LOCK to be free AND no other Unity window open, take it (O_EXCL), mark GPU_UNITY_WINDOW OPEN, exit holding it."""
import os, time
L = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_LOCK"; W = "D:/Komisaruk_Lab/Iris Study/TOOLS/GPU_UNITY_WINDOW"; TAG = "unity-look agent"
while True:
    try: w = open(W).read()
    except FileNotFoundError: w = ""
    if "OPEN" in w and TAG not in w: time.sleep(1); continue
    try:
        fd = os.open(L, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, ("%s %s (Unity Editor window)" % (TAG, time.strftime("%Y-%m-%d %H:%M:%S"))).encode()); os.close(fd); break
    except FileExistsError: time.sleep(0.2)
open(W, "w").write("OPEN %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), TAG)); print("LOCK TAKEN", time.strftime("%H:%M:%S"))
