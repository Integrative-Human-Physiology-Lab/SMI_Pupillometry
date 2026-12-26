"""arc A measured in the raw frames of clip 2, 42612-42625, started by my own motions -> clip2A.pkl"""
from gc_highfig import *
import gc_rawpos as RP
W=pickle.load(open(OUT+"clip2_steps.pkl","rb")); H={f:hp(clean(raw(1,f))[0]) for f in range(42612,42617)}
for f in range(42615,42611,-1):
    b,r=match(H[f+1],H[f],ap(W[f+1],BAND)); A=b[1]; P=W[f+1]; W[f]=np.hstack([A[:,:2]@P[:,:2],(A[:,:2]@P[:,2]+A[:,2])[:,None]]); print(f+1,"->",f,round(b[0],3),round(r[0],3) if r else None)
class M:
    def __init__(s,A): s.A=A
    def __call__(s,p): return ap(s.A,p)
    def inv(s,y): B=np.linalg.inv(np.vstack([s.A,[0,0,1]]))[:2]; return ap(B,y)
fr=list(range(42612,42626)); sel=[43,47,60]; D=pickle.load(open(OUT+"trace_KL_l.pkl","rb")); D=dict(C=D["C"][sel],par={k:v[sel] for k,v in D["par"].items()}); RP.X0,RP.Y0=1290,400; RP.GR=dict(RP.GR); RP.GR["c2"]=(1,fr); RP.Map=lambda c,f:M(W[f]); r=RP.measure(D,"c2",fr); r["ids"]=[sel[i] for i in r["keep"]]; r["o"]=(1290,400)
for i,o in zip(r["ids"],r["off"]): print(i,"across shift from the carried place per frame",np.nanmedian(o,1).round(1).tolist(),"missing",np.isnan(o).mean().round(2))
pickle.dump(dict(r=r,W=W),open(OUT+"clip2A.pkl","wb"))
