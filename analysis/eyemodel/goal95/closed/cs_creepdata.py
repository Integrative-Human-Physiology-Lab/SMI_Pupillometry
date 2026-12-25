"""creep_held frames + standard masks (CPU) -> frames_creep.npz"""
import os, sys, numpy as np; os.environ["CL_CPU"] = "1"; sys.path.insert(0, r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code"); from c1data import *
D = C1(); I, M, G = [], [], []
for g in D.sets["creep_held"]:
    im = D.frame(g); m = D.mask_closed(im)
    if m.sum() < 2000: continue
    G.append(g); I.append(im[D.YC0:]); M.append(m)
np.savez("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/frames_creep.npz", g=G, I=np.array(I, np.float32), M=np.array(M)); print(G)
