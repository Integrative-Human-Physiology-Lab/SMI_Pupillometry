# area_fit.py with ONE height shape per clump (his sheet: base, tip, bulge, tilt) instead of a free height per lash; one strength per clump; same ends for the whole clump. Same held-out frame and moved-lash controls.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from area_fit import *
CL={"K":"ABC","T":"DEF","L":"LS"};HS=np.array([(a,b,c,d) for a in(.4,1.2,2.2) for b in(1.,2.,3.,4.2,5.5,7.) for c in(-.8,0,.8) for d in(-1.2,0,1.2)]);ZG=np.array([.2,.6,1.2,2,3,4,5,6,7,8.2])
def cshapes(f,c,v,L,mir):
    O=OB[f];out=np.zeros((len(HS),len(O["y"])),np.float32);Q=[LA[f][h][min(v,len(LA[f][h])-1)] for h in CL[c]];m=np.mean([w[0][:,0].mean() for w in LA[f].values()]);A=np.vstack(Q);a,b=A.min(0),A.max(0);SE.T_=BALL[f];P=[]
    for q in Q:
        q=rs(q,24);t=(q-a)/(b-a);H=np.clip(HS[:,:1]+(HS[:,1:2]-HS[:,:1])*t[:,1]+4*t[:,1]*(1-t[:,1])*HS[:,2:3]+(t[:,0]-.5)*HS[:,3:4],.2,8.2)
        if mir==1:q=np.c_[2*m-q[:,0],q[:,1]]
        if mir in SHIFT:q=q+[SHIFT[mir],0]
        T=np.stack([SE.cast(q+[900,0],np.full(24,z),L)-[900,0] for z in ZG],1);i=np.clip(np.searchsorted(ZG,H)-1,0,len(ZG)-2);w=((H-ZG[i])/(ZG[i+1]-ZG[i]))[...,None];J=np.arange(24)[None];P.append(T[J,i]*(1-w)+T[J,i+1]*w)
    for k in range(len(HS)):
        M=np.zeros(O["ok"].shape,np.uint8)
        for p in P:
            p=p[k];p=p[np.isfinite(p).all(1)]
            if len(p)>2:cv2.polylines(M,[np.round((p-[X0,Y0])/S*16).astype(np.int32)],False,255,3,cv2.LINE_AA,4)
        if M.any():out[k]=hp(cv2.GaussianBlur(M.astype(np.float32)/255,(0,0),1.6),O["k"].astype(bool),O["W"])
    return out
NV={"K":4,"T":4,"L":1}
def cfit(X,F):
    r={f:OB[f]["y"].copy() for f in F};st={c:None for c in CL}
    for _ in range(4):
        for c in CL:
            if st[c]:
                for f in F:r[f]=r[f]+st[c][2]*X[f][c,st[c][0]][st[c][1]]
            b=(0,None)
            for v in range(NV[c]):
                n=sum(X[f][c,v]@r[f] for f in F);d=sum((X[f][c,v]**2).sum(1) for f in F)+.3;a=np.clip(n/d,0,.35);g=2*a*n-a*a*d;k=int(g.argmax())
                if g[k]>b[0]:b=(float(g[k]),(v,k,float(a[k])))
            st[c]=b[1]
            if st[c]:
                for f in F:r[f]=r[f]-st[c][2]*X[f][c,st[c][0]][st[c][1]]
    return st
def cpred(X,f,st):return sum((s[2]*X[f][c,s[0]][s[1]] for c,s in st.items() if s),np.zeros(len(OB[f]["y"]),np.float32))
def cone(job):
    (kind,arg),mir=job;L=Ld(*arg) if kind=="dir" else SE.LAMP[arg];X={f:{(c,v):cshapes(f,c,v,L,mir) for c in CL for v in range(NV[c])} for f in FR};o=[]
    for t in range(3):F=[f for i,f in enumerate(FR) if i!=t];st=cfit(X,F);o.append((np.mean([cc(cpred(X,f,st),OB[f]["y"]) for f in F]),cc(cpred(X,FR[t],st),OB[FR[t]]["y"])))
    st=cfit(X,FR);return (kind,arg),mir,o,[cc(cpred(X,f,st),OB[f]["y"]) for f in FR],{c:(s[0],HS[s[1]].tolist(),round(s[2],3)) if s else None for c,s in st.items()}
if __name__=="__main__":
    import pickle;G=[("dir",(a,e)) for a in range(-70,1,10) for e in range(0,51,10)];GL=[("lamp",k) for k in SE.LAMP]
    with Pool(3) as P:R=P.map(cone,[(g,m) for m in range(6) for g in G+GL],chunksize=2)
    pickle.dump(R,open("detect/clump_fit.pkl","wb"))
    for m,n in enumerate(("REAL","mirrored","moved +55 px","moved -55 px","moved +90 px","moved -90 px")):
        Q=[r for r in R if r[1]==m and r[0][0]=="dir"];v=np.array([[q[1] for q in r[2]] for r in Q]);k=np.argsort(-v.mean(1));fold=[v[int(np.argmax([r[2][t][0] for r in Q])),t] for t in range(3)];fi=[np.mean(r[3]) for r in Q];j=int(np.argmax(fi))
        print("%-13s best light %s unseen %.2f | best 5: %.2f | honest pick: %.2f (%s) | fitted on all three %.2f at %s"%(n,Q[k[0]][0][1],v[k[0]].mean(),v[k[:5]].mean(),np.mean(fold)," ".join("%.2f"%x for x in fold),fi[j],Q[j][0][1]),"| lamps"," ".join("%s %.2f"%(r[0][1],np.mean([q[1] for q in r[2]])) for r in R if r[1]==m and r[0][0]=="lamp"))
        if m==0:print("    clumps (ends, [base, tip, bulge, tilt] mm, strength):",Q[j][4])
