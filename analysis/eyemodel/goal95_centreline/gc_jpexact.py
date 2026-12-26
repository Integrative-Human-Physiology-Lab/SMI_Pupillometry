"""unrounded repeatability of PREREG_joint_passage.json with a bootstrap over lashes; AFTER THE FACT: share of traced LENGTH that has any line of the other set within 1 / 3 px and 25 deg (where the lines are, whatever lash they are given to). CPU only"""
import os; os.environ["CUDA_VISIBLE_DEVICES"]=""
import gc_common,mc2_gpu; mc2_gpu._held=mc2_gpu._held or True
from gc_jptest import *
def per(A,B): A,B=inn(A),inn(B); return np.array([min(seg_dist(p,q)[0].mean() for q in Q) for P,Q in ((A,B),(B,A)) for p in P])
def leng(A,B):
    A,B=inn(A),inn(B); o=[]
    for P,Q in ((A,B),(B,A)):
        q=np.concatenate(Q); t=np.concatenate([tang(x) for x in Q])
        for p in P: d=np.linalg.norm(p[:,None]-q[None],axis=2); c=np.abs(tang(p)@t.T)>=np.cos(np.radians(25)); o.append(np.where(c,d,99).min(1))
    o=np.concatenate(o); return [round(float((o<=x).mean()),3) for x in (1,3)]
ja,js,h1,h2=[J(t) for t in ("all1","all2","halfA","halfB")]; a5,a4=REFF,REFF-1; T={"(a) joint two starts":[(lines_j(ja,g),lines_j(js,g)) for g in (a5,a4)],"(b) joint halves":[(lines_j(h1,g),lines_j(h2,g)) for g in (a5,a4)],"single, two frames":[(lines_s(a4,g),lines_s(a5,g)) for g in (a5,a4)],"single, two starts":[(lines_s(a5,a5),lines_s(a5,a5,f"Q{a5}"))]}
E_={n:[per(*x) for x in L] for n,L in T.items()}; f=lambda e,x:float(np.mean([(v<=x).mean() for v in e])); rs=np.random.default_rng(0)
for n,L in T.items(): print(n,"lashes <=1 px %.4f <=3 px %.4f"%(f(E_[n],1),f(E_[n],3)),"| length near any line <=1, <=3 px:",[leng(*x) for x in L],"moved 14 px",leng([p+[14,0] for p in L[0][0]],L[0][1]))
b,s=E_["(b) joint halves"],E_["single, two frames"]
for x in (1,3):
    D=[]
    for _ in range(4000):
        i=rs.integers(0,len(b[0]),len(b[0])); j=rs.integers(0,len(s[0]),len(s[0])); D.append(f([v[i] for v in b],x)-f([v[j] for v in s],x))
    print(f"halves - single at {x} px: {f(b,x)-f(s,x):+.4f}, bootstrap 95 % {np.percentile(D,2.5):+.3f} .. {np.percentile(D,97.5):+.3f}")
