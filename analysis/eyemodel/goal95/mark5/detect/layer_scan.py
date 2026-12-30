import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from layer import *
import layer
if __name__=="__main__":
    t=time.time();ini();FR=[f for c in range(5) for f in [g for g in layer.Dt if CL[g]==c][2::max(1,sum(CL[g]==c for g in layer.Dt)//6)][:6]]
    AZ=range(-75,76,15);EL=range(-30,61,15);AB=[(a,b) for a in(0,.4,.8,1.3,2,3) for b in(-.3,0,.3)];HY=[(a,b,light(z,e,r)) for r in(38,120) for z in AZ for e in EL for a,b in AB];nm=[(r,z,e,a,b) for r in(38,120) for z in AZ for e in EL for a,b in AB]
    with Pool(3,ini) as P:R=dict(P.imap_unordered(job,[(f,HY) for f in FR]))
    X=np.array([R[f] for f in FR]);cl=np.array([CL[f]+1 for f in FR]);pickle.dump((FR,nm,X),open("detect/layer_scan.pkl","wb"));print(len(FR),"frames,",len(HY),"settings, %.0f s"%(time.time()-t));M=np.stack([X[cl==c].mean(0) for c in range(1,6)])
    print("\nbest setting per clip (near/far, side, height, slope a, bend b): match, and that setting in the other clips")
    for c in range(5):i=M[c].argmax();print("clip",c+1,nm[i],"%.3f"%M[c,i],"others",M[:,i].round(2).tolist())
    A=M.mean(0);print("\nbest over all clips");[print(nm[i],"%.3f"%A[i],M[:,i].round(2).tolist()) for i in np.argsort(-A)[:8]]
    print("\nleave one clip out: choose on 4 clips, test on the 5th");w=[]
    for c in range(5):i=np.delete(M,c,0).mean(0).argmax();w.append(i);print("test clip",c+1,nm[i],"match %.3f"%M[c,i],"| typical setting %.3f, best possible %.3f"%(np.median(M[c]),M[c].max()))
    ini();DXS=list(range(-120,121,10));print("\nlashes slid sideways (px), chosen without the tested clip");Z=[]
    for c in range(5):
        h=HY[w[c]];v=[np.mean([ncc(layer.Dt[f],shade(layer.Dt[f],h[0],h[1],h[2],dx)) for f in FR if CL[f]==c]) for dx in DXS];Z.append(v);print("clip",c+1," ".join("%+.2f"%x for x in v),"| rank of true place %d of %d"%(1+sum(q>v[12] for q in v),len(v)))
    print("mean  "," ".join("%+.2f"%x for x in np.mean(Z,0)));print("shifts"," ".join("%5d"%x for x in DXS))
