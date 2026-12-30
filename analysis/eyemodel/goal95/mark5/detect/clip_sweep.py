# which known lashes does the per-stretch lash set miss, and which step loses them: evidence, line limits, or the odd-frame check
import sys,json,re;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,clipset as Q,lash_all as L,inspect
from sd_label2 import lines,FR
H2=json.load(open("detect/hairs.json"));src=inspect.getsource(L.pieces);assert ".14,.32" in src
def pcs(lo,hi):ns=dict(L.__dict__);exec(src.replace(".14,.32","%g,%g"%(lo,hi)),ns);return ns["pieces"]
TR={}
for f in FR:
    c=lines(f)
    if c is not None:TR[f]=c
KT={}
for f in H2:
    for h in "ABCDEF":
        t=np.zeros((1080,787),np.uint8);cv2.polylines(t,[np.round(np.array(H2[f][h][0])[:,:2]-[900,0]).astype(np.int32)],False,1,1);KT.setdefault(int(f),{})[h]=t>0
def rec(H,I,all_=True):
    r=[];k={h:[] for h in "ABCDEF"}
    for f in I:
        if f not in TR and f not in KT:continue
        m=np.zeros((1080,787),np.uint8);[cv2.polylines(m,[np.round(Q.back(q,f)).astype(np.int32)],False,1,15) for h in H for q in h["all"]]
        if f in TR:r.append(m[TR[f]].mean())
        for h,t in KT.get(f,{}).items():
            if t.any():k[h].append(m[t].mean())
    return np.mean(r) if r else np.nan,{h:round(100*np.mean(v)) for h,v in k.items() if v}
if __name__=="__main__":
    P0=L.pieces;bs=inspect.getsource(Q.build)
    for lo,hi in((.14,.32),(.10,.24),(.07,.17)):
        for lim in(.01,-9):
            ns=dict(Q.__dict__);exec(bs.replace("ok=k>.01","ok=k>%g"%lim),ns);L.pieces=pcs(lo,hi)
            for c,s,I in Q.stretches():
                if c not in(1,4):continue
                A,up,H,n=ns["build"](I);r,k=rec(H,I);cn=[L.contrast(cv2.GaussianBlur(A.astype(np.float32),(0,0),.8),h["q"]).mean() for h in H];print("line limits",(lo,hi),"odd-frame check","on " if lim>0 else "off","| clip",c+1,I[0]-L.V.L[[q for q,(z,_) in enumerate(L.V.L) if z==c][0]][1]+1,"| lashes",len(H),"total length %d px"%sum(len(h["q"])*2 for h in H),"|",("traced %.0f %%"%(100*r) if r==r else "K/T per lash %s mean %.0f"%(k,np.mean(list(k.values())))),"| lines with weak contrast (<2 %%) %d"%sum(x<.02 for x in cn),flush=True)
    L.pieces=P0
