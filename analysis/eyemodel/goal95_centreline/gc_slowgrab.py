"""decode the slow passages (+ margins) from the RAW video, sequential read, decoded-frame count -> slow_frames.npz (key = first frame)"""
import cv2,numpy as np,sys,glob,time
LM="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT=LM+"goal95/centreline/"
W=[(1766,1840),(18158,18180),(36156,36182),(43192,43216),(55842,55854),(56618,56640),(62110,62122),(62395,62408)]
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"; PARTS=["LEFT_BN_070622V0215_20780207_165810.mp4","LEFT_BN_070622_V0215_20780207_165810_1.mp4"]; N0=49380; part=int(sys.argv[1])
if len(sys.argv)>2: W=eval(sys.argv[2])
Q=np.load(LM+"fullrec/q4_gray.npy",mmap_mode="r"); off=part*N0; want={g:a for a,b in W for g in range(a,b+1) if (g>=N0)==bool(part) and (g//9000%2==0)}; D={}; C=cv2.VideoCapture(RAW+PARTS[part]); t=time.time(); name=sys.argv[3] if len(sys.argv)>3 else "slow_frames"
for k in range(max(want)-off+1):
    g=k+off
    if g in want:
        ok,f=C.read(); assert ok; y=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); D.setdefault(want[g],[]).append(y)
        if g in dict(W): q=cv2.resize(y,(480,270),interpolation=cv2.INTER_AREA).astype(float); print(g,"difference to the frame cache at -1,0,+1",[round(float(np.abs(q-Q[g+j]).mean()),2) for j in (-1,0,1)],f"{time.time()-t:.0f}s",flush=True)
    else: assert C.grab()
np.savez(OUT+f"{name}_{part}.npz",**{str(a):np.stack(v) for a,v in D.items()}); print("DONE",flush=True)
