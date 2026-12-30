import json,numpy as np;from move import *;from concurrent.futures import ProcessPoolExecutor
from tracer import rs,tang,on,an;from scipy.spatial import cKDTree
Q=json.load(open(M+"lines.json"))["lines"];C={50006:0,50040:0,42616:1,42954:2,42966:2,42716:4};L={f:[rs(np.array(q["pts"],float)-[900,0]) for q in Q if q["frame"]==f] for f in C}
def ag(k):a,f=k;return [agree(a,f,field(a,f,l)) for l in(False,True)]
if __name__=="__main__":
    FR=json.load(open(M+"frames.json"));P=[]
    for c in range(5):F=[f for k,f in FR if k==c];P+=[(a,a+g) for a in F for g in(1,3) if a+g in F]
    with ProcessPoolExecutor(8) as ex:R=np.array(list(ex.map(ag,P,chunksize=4)))
    J=np.array([abs(TOP[f].mean()-TOP[a].mean()) for a,f in P])
    for lo,hi in((0,5),(5,20),(20,60),(60,400)):m=(J>=lo)&(J<hi);print("lid moved %3d-%3d px: pairs %3d | detail match, flow alone %.2f, lash line + flow %.2f"%(lo,hi,m.sum(),*R[m].mean(0)))
    # carried tracings between two traced frames of the same clip and across clips
    for a,f in((50006,50040),(50040,50006),(42954,42966),(42966,42954),(42616,42954),(42616,42716),(42954,42716),(50006,42616)):
        o=[]
        for l in(False,True):
            F=field(a,f,l);c=[np.array(x)+np.array([F[int(min(max(p[1],0),1079)),int(min(max(p[0],0),959))] for p in x]) for x in L[a]];q=np.concatenate(c);t=np.concatenate([an(x) for x in c]);P_=np.concatenate(L[f]);A_=np.concatenate([an(x) for x in L[f]]);k=cKDTree(P_);n=np.c_[-np.sin(t),np.cos(t)];o+=[on(P_,A_,k,q,t).mean(),(on(P_,A_,k,q+12*n,t).mean()+on(P_,A_,k,q-12*n,t).mean())/2]
        print(a,"->",f,"lid %+.0f px | tracing lands on tracing: flow alone %.2f (12 px beside %.2f) | with lash line %.2f (beside %.2f)"%(TOP[f].mean()-TOP[a].mean(),*o))
