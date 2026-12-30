# lash set per stretch (clipset) + our older tricks: (1) side spurs < 14 px cut; (2) JOINS from strand_forms.py (Valentin's K 1 strands): an end that points at another line within 30 px joins it, as an extra version; (3) TIPS from ktip.py / tlen.py: every end is followed on, step by step, as long as the picture (even frames) shows a line; kept only if the odd frames show it too.
import sys,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L,clipset as Q
u=lambda v:v/(np.hypot(*v)+1e-9)
P0=L.pieces
def pieces(e):
    S,c=P0(e)
    for _ in range(2):S=[s for s in S if not((s[1][0]>0)!=(s[1][1]>0) and s[2]<14)]
    return S,c
def bridge(a,b):
    d=np.hypot(*(b[0]-a[-1]));ta=u(a[-1]-a[-min(len(a),8)])*d;tb=u(b[min(7,len(b)-1)]-b[0])*d;s=np.linspace(0,1,max(int(d/2),3))[1:-1,None];return (2*s**3-3*s**2+1)*a[-1]+(s**3-2*s**2+s)*ta+(3*s**2-2*s**3)*b[0]+(s**3-s**2)*tb
def seg(p,a,n=24):return p+np.arange(2,n+1,2.)[:,None]*np.array([np.cos(a),np.sin(a)])
def con(A,q):return float(np.mean(np.clip(L.contrast(A,q),-.05,.10)))
def net(M,q):return float(np.mean(cv2.remap(M,q[None,:,0].astype(np.float32),q[None,:,1].astype(np.float32),1)[0]))
def follow(q,X,lim=.012,mx=160):
    A,M,A2,ok=X;p=q[-1].copy();d=q[-1]-q[-min(9,len(q))];a=np.arctan2(d[1],d[0]);o=[]
    while len(o)*4<mx:
        c=[(con(A,seg(p,a+t))-.02*abs(t),a+t) for t in np.radians([-16,-11,-7,-3,0,3,7,11,16])];s,b=max(c);z=seg(p,b);i=np.round(z[-1]).astype(int)
        if not(0<=i[0]<787 and 0<=i[1]<1080) or not ok[i[1],i[0]] or s<lim or con(A2,z)<lim*.6 or (net(M,z)<12 and s<.03):break
        a=.5*a+.5*b;p=p+4*np.array([np.cos(a),np.sin(a)]);o.append(p.copy())
    return np.array(o)
def build(I):
    L.pieces=pieces;A,up,H,n=Q.build(I);L.pieces=P0
    a,U,N,w=Q.mean(I[::2]);T=Q.mean(I[1::2] or I);g=lambda z:cv2.GaussianBlur(z.astype(np.float32),(0,0),1.);_,lo=Q.lids(I);ok=(w>.5)&(L.y_<lo[None]-8)&(L.y_>up[None]-45);X=(g(a),np.maximum(U,N).astype(np.float32),g(T[0]),ok);EV=Q.evid(T);nj=ne=0;px=0
    B=[h["q"].copy() for h in H]
    for i,h in enumerate(H):                                            # joins
        q=B[i];t=u(q[-1]-q[-min(8,len(q))]);best=None
        for j,b in enumerate(B):
            if i==j:continue
            r=np.hypot(*(b-q[-1]).T);k=int(r.argmin())
            if r[k]<5 or r[k]>30:                                          # touching already or too far
                if r[k]<5 and len(b)-k>6 and i>j and False:pass
                if r[k]>30 or len(b)-k<=6:continue
            m=k
            while m<len(b)-6 and (b[m]-q[-1])@t<.8*np.hypot(*(b[m]-q[-1])):m+=1
            e=b[m]-q[-1];tb=u(b[min(m+7,len(b)-1)]-b[m]);G=np.hypot(*e)
            if G>45 or len(b)-m<6 or u(e)@t<.7 or t@tb<.67:continue
            br=bridge(q,b[m:]);s=con(X[2],br) if len(br)>1 else 1
            if best is None or G-300*s<best[0]:best=(G-300*s,np.vstack([q,br,b[m:]]),s,br)
        if best is not None and (best[2]>.004 or net(X[1],best[3])>25):h["all"].append(best[1]);h["join"]=best[1];nj+=1
    fake=[0,0]
    for i,h in enumerate(H):                                            # tips
        for q in ([h["join"]] if "join" in h else [])+[h["q"]]:
            if min(np.hypot(*(b-q[-1]).T).min() for j,b in enumerate(B) if j!=i)<6 and "join" not in h:continue
            e=follow(q,X)
            if len(e)>=4:
                z=np.vstack([q,e]);s=np.r_[0,np.cumsum(np.hypot(*np.diff(z,axis=0).T))];v=np.arange(0,s[-1],2.);z=np.c_[np.interp(v,s,z[:,0]),np.interp(v,s,z[:,1])];h["all"].append(z);ne+=1;px+=len(e)*4
                h["q"]=z if len(z)>len(h["q"]) else h["q"]
        q=B[i];n_=np.array([-u(q[-1]-q[-min(9,len(q))])[1],u(q[-1]-q[-min(9,len(q))])[0]])
        for s in(-13,13):                                                  # control: the same end moved sideways, off every line
            z=q+s*n_
            if min(np.hypot(*(b-z[-1]).T).min() for b in B)>9:e=follow(z,X);fake[0]+=len(e)*4;fake[1]+=1
        if "join" in h and len(h["join"])>len(h["q"]):h["q"]=h["join"]
    return A,up,H,n,(nj,ne,px,fake)
if __name__=="__main__":
    B={}
    for c,s,I in Q.stretches():
        if len(I)<2:continue
        A,up,H,n,(nj,ne,px,fk)=build(I);B[c,s]=dict(frames=I,H=H,lab=Q.group(H));print("clip",c+1,I[0],I[-1],"| lashes",len(H),"| joined",nj,"| ends carried on",ne,"mean %.0f px"%(px/max(ne,1)),"| control: false ends carried on %.0f px on average (%d ends)"%(fk[0]/max(fk[1],1),fk[1]),"against %.0f px per real end"%(px/max(len(H),1)),flush=True)
    pickle.dump(B,open("detect/clipset.pkl","wb"))
