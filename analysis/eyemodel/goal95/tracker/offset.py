"""how far do the tracked lines sit beside the line found in the same frame, and does a line's length change between blinks? (why joining failed)"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle
from scipy.spatial import cKDTree
I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));TT={c:{t["id"]:t for t in L} for c,L in I["TT"].items()};G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));D=[];LN=[];Q=[]
for g in G:
    l=[]
    for c,k in g.items():
        t=TT[c][k];n=[]
        for f in t["seen"]:
            if f not in t["h"] or not len(S.C[f]):continue
            q=rt.res(np.asarray(t["h"][f],float),24);n.append(np.hypot(*(q[-1]-q[0])));b=min(((np.median(cKDTree(p["pts"]).query(q)[0]),p) for p in S.C[f]),key=lambda z:z[0]);D.append(b[0]);e=np.asarray(b[1]["pts"],float);Q.append((n[-1],np.hypot(*(e[-1]-e[0]))))
        if n:l.append(np.median(n))
    if len(l)>=3:LN.append(max(l)/max(min(l),1))
D=np.array(D);Q=np.array(Q);print("tracked line to nearest found line, px: median %.1f, 75%% %.1f, 90%% %.1f"%tuple(np.percentile(D,[50,75,90])));print("same lash, longest/shortest blink: median %.1f times, 75%% %.1f"%tuple(np.percentile(LN,[50,75])));print("length tracked %.0f px, found line it sits on %.0f px (medians)"%tuple(np.median(Q,0)));r=Q[:,1]/Q[:,0];print("found line more than 1.5x longer than the tracked one: %.2f of frames, more than 2x: %.2f"%((r>1.5).mean(),(r>2).mean()))
