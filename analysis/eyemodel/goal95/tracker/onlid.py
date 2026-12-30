"""which inventory lines start far below the lash line (eyeball: vessels, shadows, reflections)? height of the upper end below the lash line, open-lid frames"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle
I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));TT=I["TT"];G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));R=[]
for i,g in enumerate(G):
    v=[]
    for c,k in g.items():
        t=next(t for t in TT[c] if t["id"]==k)
        for f in t["seen"]:
            if f in t["h"] and S.H[f]<S.H[rt.FF[c][0]]+60:
                q=np.asarray(t["h"][f]);x=np.clip(q[:,0].astype(int),0,786);v.append((q[:,1]-np.asarray(S.K.TOP[f])[x]).min())
    R.append((i+1,len(g),np.median(v) if v else np.nan))
R=np.array(R);print("lines in >=3 blinks",len(R),"| upper end below lash line, px: quartiles",np.nanpercentile(R[:,2],[10,25,50,75,90]).round())
for n in(60,80,100,130):print("starts more than %d px below: %d lines, of those seen in >=6 blinks %d"%(n,(R[:,2]>n).sum(),((R[:,2]>n)&(R[:,1]>=6)).sum()))
print("lines I saw on the eyeball:",[(int(a),int(b),round(float(h))) for a,b,h in R if a in(23,28,43,60)]," clear lashes:",[(int(a),int(b),round(float(h))) for a,b,h in R if a in(2,3,4,5,10,13,16)])
