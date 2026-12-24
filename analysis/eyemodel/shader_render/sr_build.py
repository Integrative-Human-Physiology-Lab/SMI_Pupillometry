"""compile the CUDA kernels (CPU only: nvcc + MSVC; run inside cuda_tools/cudaenv.bat)"""
import time, sr_lash
t = time.time(); e = sr_lash.ext(); print("built", e, "%.0f s" % (time.time() - t))
