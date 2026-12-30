# height, or just a smooth (not affine) stretch of the picture with the lid? sizes per lash (px sideways per 10 px of lid) compared with a smooth quadratic field of place; what is left over must still repeat across the blink, and neighbours that cross must differ
import sys,io,contextlib;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/height_lid.py").read())
D={}
for nm in RES:
    O,N,U,P=setup(nm);l=lidh(nm);l=l-l.mean();w=list(range(O.shape[1]));o=deaff(O,N,P,w);s=np.einsum("t,thp->hp",l,o)/(l@l)*10;res=o-l[:,None,None]/10*s;se=np.sqrt((res**2).sum(0)/(len(l)-2)/(l@l))*10;D[nm]=(s,se,N.mean(0),P.mean(0),o,l)
def X2(N,P):p=(P-P0)/100;q=[p[...,0]**2,p[...,0]*p[...,1],p[...,1]**2];return np.stack([N[...,a]*v for a in(0,1) for v in q]+[N[...,a]*v for a in(0,1) for v in(np.ones_like(q[0]),p[...,0],p[...,1])],-1)
def loo(s,N,P):
    L=len(s);X=X2(N,P);o=np.zeros_like(s)
    for h in range(L):w=np.arange(L)!=h;A=X[w].reshape(-1,12);o[h]=X[h]@np.linalg.solve(A.T@A+.3*np.eye(12),A.T@s[w].ravel())
    return o
S_=[]
for nm in D:
    s,se,N,P,o,l=D[nm];P0=P.mean((0,1));q=loo(s,N,P);S_.append((s,s-q,se));print(nm,"size px per 10 px lid: rms %.3f, error of one size %.3f | a smooth stretch (from the other lashes) explains %.2f"%(np.sqrt((s**2).mean()),np.median(se),1-((s-q)**2).sum()/(s**2).sum()))
r=np.random.default_rng(0)
for k,t in((0,"sizes"),(1,"sizes minus smooth stretch")):
    a,b=S_[0][k],S_[1][k];f=lambda a,b:np.corrcoef(a.ravel(),b.ravel())[0,1];n=[f(a[r.permutation(len(a))],b) for _ in range(1000)];print("%-28s before against after the blink: r %.2f over 26 x 6 places, middle of lash r %.2f | lashes swapped: best %.2f, as good %d of 1000 | slope after/before %.2f"%(t,f(a,b),f(a.mean(1),b.mean(1)),max(n),sum(v>=f(a,b) for v in n),(a*b).sum()/(a*a).sum()))
import strand_set as SS;A=SS.strands();a,b=S_[0][0],S_[1][0]
print("lash: root->tip before | after");[print("  %2d %-9s"%(i,A[i][0]),a[i].round(2).tolist(),"|",b[i].round(2).tolist()) for i in range(len(a))]
