# K2b: do two crossing lashes touch? the crossing point measured along both lashes in every frame; touching = stays, overlapping = slides with the lid. known lashes (first 22), tracked places. planted: touching pair and pair at different depths with the same place noise
import numpy as np,pickle
S=pickle.load(open("detect/strand_all.pkl","rb"));OUT=S["OUT"];HG=np.array([h for h in sorted(OUT) if OUT[h]["corr"]>=.7]);ep=np.r_[0,np.cumsum(np.diff(HG)>2)];L=len(S["C"]);C=[np.asarray(c,float) for c in S["C"]]
def al(x):return np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))]
def cross(a,b):   # crossing place along a and b (px), with the ends made longer by 6 px; None when they do not cross
    e=lambda x:np.vstack([x[0]-(x[2]-x[0])/np.hypot(*(x[2]-x[0]))*6,x,x[-1]+(x[-1]-x[-3])/np.hypot(*(x[-1]-x[-3]))*6]);A,B=e(a),e(b);p,r=A[:-1],np.diff(A,axis=0);q,s=B[:-1],np.diff(B,axis=0);d=r[:,None,0]*s[None,:,1]-r[:,None,1]*s[None,:,0];w=q[None]-p[:,None];d=np.where(np.abs(d)<1e-9,1e-9,d);t=(w[...,0]*s[None,:,1]-w[...,1]*s[None,:,0])/d;u=(w[...,0]*r[:,None,1]-w[...,1]*r[:,None,0])/d;ok=np.argwhere((t>=0)&(t<1)&(u>=0)&(u<1))
    if not len(ok):return None
    i,j=ok[0];ang=np.degrees(np.arcsin(min(1,abs(d[i,j])/np.hypot(*r[i])/np.hypot(*s[j]))));return al(A)[i]+t[i,j]*np.hypot(*r[i])-6,al(B)[j]+u[i,j]*np.hypot(*s[j])-6,ang
lid=np.array([float(OUT[h]["lid"]) for h in HG]);R=[];rng=np.random.default_rng(1)
def judge(sa,sb,ang,k):   # sliding inside openings: robust spread around each opening's own middle, times sin(angle) = sideways px, so that flat crossings are not punished
    v=[];m=[]
    for e in np.unique(ep[k]):
        q=ep[k]==e
        if q.sum()>=4:v+=list(np.hypot(sa[q]-np.median(sa[q]),sb[q]-np.median(sb[q]))*np.sin(np.radians(ang)));m.append((np.median(sa[q]),np.median(sb[q])))
    if len(v)<15 or len(m)<3:return None
    m=np.array(m);return np.median(v),np.median(np.hypot(*(m-np.median(m,0)).T))*np.sin(np.radians(ang)),len(v),len(m)
for i in range(L):
    for j in range(i+1,L):
        r=[];k=[]
        for n,h in enumerate(HG):
            c=cross(np.asarray(OUT[h]["X"][i],float),np.asarray(OUT[h]["X"][j],float))
            if c:r.append(c);k.append(n)
        if len(k)<30:continue
        r=np.array(r);k=np.array(k);g=judge(r[:,0],r[:,1],np.median(r[:,2]),k)
        if g is None:continue
        # planted for this pair: frame shapes of i and j from one flat move of C (touching: no depth difference; overlapping: extra move of b with the lid, 1 px per 25 px lid) + .5 px place noise
        pl=[]
        for dz in(0.,.04):
            q=[];kk=[]
            for n in k:
                t=np.array([.25,1.])*dz*(lid[n]-np.median(lid[k]));c=cross(C[i]+rng.normal(0,.5,2),C[j]+t+rng.normal(0,.5,2))
                if c:q.append(c);kk.append(n)
            q=np.array(q);kk=np.array(kk);o=judge(q[:,0],q[:,1],np.median(q[:,2]),kk) if len(kk)>=30 else None;pl.append(o)
        R.append((i,j,len(k)/len(HG),np.median(r[:,2]),g,pl))
R.sort(key=lambda x:x[4][0]);print("crossing pairs with enough frames:",len(R));f=lambda o:"%.2f / %.2f"%(o[0],o[1]) if o else "-"
print("pair | share of frames crossing | angle | slide inside an opening / between openings, sideways px | planted touching | planted overlapping")
for i,j,s,a,g,pl in R:print("%2d-%2d | %.2f | %3.0f | %s | %s | %s"%(i,j,s,a,f(g),f(pl[0]),f(pl[1])))
pickle.dump(R,open("detect/touch.pkl","wb"))
