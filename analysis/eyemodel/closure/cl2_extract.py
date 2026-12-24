"""Full-resolution picture-area grey windows around the closures (sequential decode; RAW read-only).
usage: cl2_extract.py NAME G0 G1   -> closure/windows/NAME.npy (uint8, frames x 1080 x 1451) + NAME_frames.npy"""
import sys, numpy as np, time
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
name, g0, g1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(OUT + "windows", exist_ok=True)
A = np.lib.format.open_memmap(OUT + f"windows/{name}.npy", mode="w+", dtype=np.uint8, shape=(g1 - g0, 1080, 1451))
t0 = time.time(); n = 0
for g, im in read_range(g0, g1):
    A[g - g0] = im[:, PIC_X0:PIC_X0 + 1451]; n += 1
A.flush(); np.save(OUT + f"windows/{name}_frames.npy", np.arange(g0, g0 + n))
print(name, "frames", n, "of", g1 - g0, "%.0f s" % (time.time() - t0))
