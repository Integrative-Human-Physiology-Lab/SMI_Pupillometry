"""Crossing-aware linker (step 2): curves are cut at junction kinks, then end points are joined by TENSOR VOTING affinity (Medioni, Lee & Tang 2000:
stick decay DF = exp(-(s^2 + c k^2) / S^2), s = arc length and k = curvature of the circle continuing one end's tangent to the other end; both
directions must agree), one join per end, greedy from the strongest. A join needs image support: a dark ridge along the Hermite bridge, or a
bridge hidden by another curve / the sparkle mask. Generic: no trace of Valentin's enters."""
import numpy as np
from gc_steger import resample
def turn_cut(P,h=5,maxdeg=40,minlen=8):
    P=resample(P); n=len(P)
    if n<2*h+3: return [P]
    a=P[h:-h]-P[:-2*h]; b=P[2*h:]-P[h:-h]; ang=np.degrees(np.abs(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1)))); cuts=[]; ang=ang.copy()
    while ang.max()>maxdeg: i=int(ang.argmax()); cuts.append(i+h); ang[max(0,i-2*h):i+2*h]=0
    out=[]; e=[0]+sorted(cuts)+[n]
    for i,j in zip(e[:-1],e[1:]):
        i2=i+(2 if i else 0); j2=j-(2 if j<n else 0)
        if j2-i2>=minlen: out.append(P[i2:j2])
    return out
def end_t(P,which,m=9):
    Q=P[:m] if which==0 else P[::-1][:m]; Q=Q[1:] if len(Q)>4 else Q; c=Q.mean(0); u=np.linalg.svd(Q-c)[2][0]; d=Q[0]-Q[-1]; return u*np.sign(u@d or 1)      # outward unit tangent
S_=14.; C_=-16*np.log(.1)*(S_-1)/np.pi**2
def df(a,ta,b):
    v=b-a; l=np.linalg.norm(v)
    if l<1e-6: return 1.,0.
    th=np.arctan2(ta[0]*v[1]-ta[1]*v[0],ta@v)
    if abs(th)>np.pi/4: return 0.,th
    s=l if abs(th)<1e-3 else th*l/np.sin(th); k=2*np.sin(th)/l; return float(np.exp(-(s*s+C_*k*k*S_)/S_**2)),th
def hermite(a,ta,b,tb):
    l=np.linalg.norm(b-a); n=max(2,int(l)+1); u=np.linspace(0,1,n+1)[1:-1,None]; return (2*u**3-3*u**2+1)*a+(u**3-2*u**2+u)*l*ta+(-2*u**3+3*u**2)*b-(u**3-u**2)*l*tb
def net_turn(a,h,b):
    P=resample(np.concatenate([x for x in (a,h,b) if len(x)]),6.); t=np.diff(P,axis=0); g=np.unwrap(np.arctan2(t[:,1],t[:,0])); return np.ptp(g) if len(g)>1 else 0.
def trim_ends(P,con,frac=.35,run=6):
    """end detection: cut an end where the fitted contrast stays below frac x the curve's median for >= run px"""
    m=np.median(con); lo=con<frac*m; i,j=0,len(P)
    while i<j-run and lo[i:i+run].mean()>.6: i+=1
    while j>i+run and lo[j-run:j].mean()>.6: j-=1
    return P[i:j],con[i:j]
def link(curves,lam,mask,maxgap=25,maxdir=35,minaff=.02,lo=1.0,rounds=4,spk_gap=8,maxlen=260,maxturn=2.2):
    H,W=lam.shape; cs=[np.asarray(c,float) for c in curves]; nj=0
    for _ in range(rounds):
        E=[(i,w,c[0] if w==0 else c[-1],end_t(c,w)) for i,c in enumerate(cs) for w in (0,1)]; X=np.array([e[2] for e in E]); cov=np.zeros((H,W),np.int32)
        import cv2
        for i,c in enumerate(cs): cv2.polylines(cov,[np.round(c).astype(np.int32)],False,i+1,5)
        cand=[]
        for i in range(len(E)):
            for j in np.where(np.linalg.norm(X-X[i],axis=1)<=maxgap)[0]:
                if j<=i or E[i][0]==E[j][0]: continue
                a,ta,b,tb=E[i][2],E[i][3],E[j][2],E[j][3]; dirc=np.degrees(np.arccos(np.clip(-(ta@tb),-1,1)))
                if dirc>maxdir: continue
                f1,_=df(a,ta,b); f2,_=df(b,tb,a); aff=np.sqrt(f1*f2)
                if aff<minaff: continue
                h=hermite(a,ta,b,tb)
                if len(h):
                    q=np.round(h).astype(int); q[:,0]=q[:,0].clip(0,W-1); q[:,1]=q[:,1].clip(0,H-1); own=cov[q[:,1],q[:,0]]; hid=(~mask[q[:,1],q[:,0]])|((own>0)&(own!=E[i][0]+1)&(own!=E[j][0]+1)); sup=hid|(lam[q[:,1],q[:,0]]>lo)
                    if (~mask[q[:,1],q[:,0]]).sum()>spk_gap: continue            # over-linking guard: a bridge hidden by sparkle carries no evidence
                    if sup.mean()<.7: continue
                ca,cb=cs[E[i][0]],cs[E[j][0]]                                      # joint plausibility: projected length and net turning of the joined curve
                if len(ca)+len(cb)+len(h)>maxlen: continue
                if abs(net_turn(ca if E[i][1]==1 else ca[::-1],h,cb if E[j][1]==0 else cb[::-1]))>maxturn: continue
                cand.append((aff,i,j,h))
        cand.sort(key=lambda c:-c[0]); used=set(); par={}; joins={}
        for aff,i,j,h in cand:
            if i in used or j in used: continue
            used|={i,j}; joins[i]=(j,h); joins[j]=(i,h[::-1])
        if not joins: break
        nj+=len(joins)//2; done=set(); out=[]
        for s0 in range(len(cs)):
            if s0 in done: continue
            cur,ent=s0,None                                                   # walk to one free end (cycle-safe)
            seen=set(); w=0
            while 2*cur+w in joins and cur not in seen: seen.add(cur); j=joins[2*cur+w][0]; cur,w=j//2,1-j%2
            w=w; start=cur; chain=[]; c_,en=cur,w                              # en = entry end of c_
            while c_ not in done:
                done.add(c_); chain.append(cs[c_] if en==0 else cs[c_][::-1]); ex=2*c_+(1-en)
                if ex not in joins: break
                j,h=joins[ex]; 
                if j//2 in done: break
                chain.append(h); c_,en=j//2,j%2
            out.append(resample(np.concatenate([x for x in chain if len(x)])))
        cs=out
    return cs,nj
if __name__=="__main__":                                                       # L27 smoke: a U in 3 pieces with a crossing line -> one U, one line
    t=np.linspace(0,np.pi,140); U=np.stack([60+40*np.cos(t),30+45*np.sin(t)],1); L=np.stack([np.full(90,60.),np.linspace(20,110,90)],1); U=resample(U)
    pc=[U[:40],U[52:80],U[92:],L[:50],L[62:]]; lam=np.full((130,130),5.); cs,n=link(pc,lam,np.ones((130,130),bool)); print("smoke: curves",len(cs),"joins",n,"lengths",[len(c) for c in cs]); assert len(cs)==2 and max(map(len,cs))>=len(U)-3
