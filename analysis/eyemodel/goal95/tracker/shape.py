"""what shape should a lash have in a frame? first piece seen (tracker now) against pieces seen in OTHER frames carried with the lid (nearest in time; most alike lid height).
frame left out: every point of its found line to the predicted line. nearest frame is held at least GAP frames away, to mimic a lash that is hidden for a while."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,json
def rigid(A,B):a,b=A.mean(0),B.mean(0);U,_,V=np.linalg.svd((A-a).T@(B-b));D=np.diag([1,np.sign(np.linalg.det(V.T@U.T))]);R=V.T@D@U.T;return lambda p:(p-a)@R.T+b
def piece(t,g):return rt.res(np.asarray(S.C[g][t["seen"][g]]["pts"],float),30)
def carry(t,g,f):return rigid(np.asarray(t["h"][g]),np.asarray(t["h"][f]))(piece(t,g))
def pick(t,f,F,gap,how):
    i=F.index(f);G=[g for g in t["seen"] if g in t["h"] and abs(F.index(g)-i)>=gap]
    if not G:return None
    return min(G,key=(lambda g:abs(F.index(g)-i)) if how=="time" else (lambda g:(abs(S.H[g]-S.H[f])>12,abs(S.H[g]-S.H[f])//12,abs(F.index(g)-i))))
def miss(q,p):d=cKDTree(rt.res(np.asarray(p,float),60)).query(q)[0];return np.median(d),(d<3).mean()
if __name__=="__main__":
    TT=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"))["TT"];cs=sorted(TT);print("median over blinks of: median distance px / share of the found line within 3 px")
    for gap in(1,3,8):
        R=[]
        for c in cs:
            F=list(rt.FF[c])
            for t in TT[c]:
                for f in t["seen"]:
                    if f not in t["h"]:continue
                    a,b=pick(t,f,F,gap,"time"),pick(t,f,F,gap,"lid")
                    if a is None:continue
                    q=piece(t,f);h0=np.asarray(t["h"][f]);R.append((c,abs(S.H[f]-S.H[F[0]])>60,*miss(q,h0),*miss(q,carry(t,a,f)),*miss(q,carry(t,b,f))))
        R=np.array(R)
        for nm,m in(("open lid",R[:,1]==0),("lid moving or low",R[:,1]==1)):
            u=np.array([[np.median(R[m&(R[:,0]==c),k]) if k%2==0 else R[m&(R[:,0]==c),k].mean() for k in range(2,8)] for c in cs if (m&(R[:,0]==c)).sum()>5]);v=np.median(u,0);print("frames away >= %d, %s (%d): first piece %.1f / %.2f | nearest in time %.1f / %.2f, better in %d of %d blinks | similar lid %.1f / %.2f, better in %d"%(gap,nm,m.sum(),v[0],v[1],v[2],v[3],(u[:,3]>u[:,1]).sum(),len(u),v[4],v[5],(u[:,5]>u[:,1]).sum()))
    print("SHAPEDONE")
