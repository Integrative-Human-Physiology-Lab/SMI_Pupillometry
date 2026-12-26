"""SMALLEST ERROR ONE 12-FRAME STACK CAN VERIFY. Linearised joint fit at the fitted T solution: sd of a curve's position averaged over a 10 px and a 20 px piece, with neighbours' positions, darkness and
width and a local background all unknown at the same time (no smoothness prior). Noise = the REAL noise field ((half a - half b)/sqrt 2 of a clip run, 12 frames each), propagated through the estimator
at many shifts, so its spatial correlation is included. CPU."""
from gc_metric import *
from math import sqrt
from scipy.special import erf
ph=lambda x:.5*(1+erf(x/sqrt(2))); f=pickle.load(open(OUT+"trace_T.pkl","rb")); C=traces("T")[1]; I=f["I"]; B=f["B"]; H,W=I.shape; A=[np.load(OUT+f"stack_Cr{g}{h}.npz")["mean"][:H] for g in (49626,49442,49885) for h in "ab"]; NO=[]
for a,b in zip(A[::2],A[1::2]): d=(a-b)/sqrt(2); d=d-cv2.GaussianBlur(d,(0,0),12); NO.append(d)
m=f["mask"]; print("noise sd of a 12-frame stack in the band, grey:",[round(float(1.4826*np.median(np.abs(n[m]))),2) for n in NO]); ac=[float(np.corrcoef(NO[0][:,:-k][m[:,:-k]],NO[0][:,k:][m[:,:-k]])[0,1]) for k in (1,2,3,5)]; print("noise correlation at 1 2 3 5 px",np.round(ac,2))
P=[c["P"] for c in C]; w=[c["w"] for c in C]; s=[c["s"] for c in C]; con=[c["con"] for c in C]; T=[tang(p) for p in P]; bb=np.array([np.r_[p.min(0),p.max(0)] for p in P]); rs=np.random.default_rng(0); out=[]
def bar(d,w,s): return ph((d+w/2)/s)-ph((d-w/2)/s)
for i,c in enumerate(C):
    if c["hug"] or c["med"]<4 or c["len"]<20 or c["alpha"]<.15: continue
    for k in range(5,len(P[i])-5,20):
        e={}
        for L in (10,20):
            lo,hi=max(0,k-L//2),min(len(P[i])-1,k+L//2); p0=P[i][k]; x0,y0=int(p0[0])-16,int(p0[1])-16
            if x0<0 or y0<0 or x0+33>W or y0+33>H: break
            yy,xx=np.mgrid[y0:y0+33,x0:x0+33]; X=np.stack([xx.ravel(),yy.ravel()],1).astype(float); t=T[i][k]; nn=np.array([-t[1],t[0]]); al=(X-p0)@t; pe=(X-p0)@nn; use=(np.abs(al)<=L/2)&(np.abs(pe)<=14)&m[y0:y0+33,x0:x0+33].ravel(); J=[]
            for j in range(len(P)):
                if j!=i and (bb[j][0]>p0[0]+18 or bb[j][2]<p0[0]-18 or bb[j][1]>p0[1]+18 or bb[j][3]<p0[1]-18): continue
                D=X[:,None]-P[j][None]; d2=(D**2).sum(2); q=d2.argmin(1); r=D[np.arange(len(X)),q]; tj=T[j][q]; d=-r[:,0]*tj[:,1]+r[:,1]*tj[:,0]; cap=np.abs((r*tj).sum(1))<1.5
                if not (use&cap&(np.abs(d)<8)).any(): continue
                ww,ss=w[j][q],s[j][q]; peak=np.maximum(bar(0,ww,ss),.05); a=con[j][q]/peak; g=lambda d,ww:-a*bar(d,ww,ss)*cap; J+=[(g(d+.05,ww)-g(d-.05,ww))/.1*(-1 if j!=i else -1),g(d,ww),(g(d,ww+.1)-g(d,ww-.1))/.2]; 
                if j==i: me=len(J)-3
            J+=[np.ones(len(X)),al,pe,pe*pe/50.]; G=np.stack(J,1)[use]
            if len(G)<30: break
            R=np.linalg.solve(G.T@G+1e-6*np.trace(G.T@G)/G.shape[1]*np.eye(G.shape[1]),G.T)[me]; v=[]
            for n in NO:
                for _ in range(40):
                    a_,b_=rs.integers(0,W-33),rs.integers(0,H-33)
                    if m[b_:b_+33,a_:a_+33].mean()>.8: v.append(R@n[b_:b_+33,a_:a_+33].ravel()[use])
            e[L]=np.std(v)
        if len(e)==2: out.append([i,k,c["con"][k],c["near"][k],c["res"][k],c["fwhm"][k],e[10],e[20],p0[0],p0[1]])
o=np.array(out); np.save(OUT+"bound.npy",o); E=lambda x:.8*x      # sd -> mean absolute error
print("pieces",len(o),"on",len(set(o[:,0])),"lashes")
for nm,g in (("all traceable",o[:,0]>=0),("resolvable",o[:,4]>0),("crowded (not resolvable)",o[:,4]==0),("contrast >= 16",o[:,2]>=16),("contrast 8-16",(o[:,2]>=8)&(o[:,2]<16)),("contrast < 8",o[:,2]<8),("neighbour >= 15 px",o[:,3]>=15),("neighbour 8-15 px",(o[:,3]>=8)&(o[:,3]<15)),("neighbour < 8 px",o[:,3]<8)):
    for col,L in ((6,10),(7,20)): x=E(o[g,col]); print(f"  {nm:26s} {L} px pieces n {g.sum():4d} | best possible mean |error|, px: median {np.median(x):.2f} p25 {np.percentile(x,25):.2f} p75 {np.percentile(x,75):.2f} | share <= 0.2: {100*np.mean(x<=.2):.0f} %, <= 0.1: {100*np.mean(x<=.1):.0f} %")
