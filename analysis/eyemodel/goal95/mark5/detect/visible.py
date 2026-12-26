# can each piece of a lash still be seen? dark-line contrast in the line's own direction, compared with parallel copies of the line beside it
from have import *
m=json.load(open("marks.json"));I={g:i for i,(c,g) in enumerate(V.L)}
def carryP(p,f,g):
    p=np.asarray(p,np.float32)+np.float32([900,0])
    if f!=g:u,v=V.field(2*I[f]+1,p[:,:1],p[:,1:]);u,v=V.field(2*I[g],u,v);p=np.c_[u,v]
    return p-[900,0]
_R={}
def resp(f):
    if f not in _R:l,g=logim(im(f));_R[f]=np.stack([cv2.filter2D(l,cv2.CV_32F,K2[2.4,t],borderType=1) for t in TH])
    return _R[f]
def along(p,f,n=24):
    q=rs(p,n);d=np.gradient(q,axis=0);a=(np.degrees(np.arctan2(d[:,1],d[:,0]))%180/10).round().astype(int)%len(TH);nn=np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None];r=resp(f);o=[]
    for k in range(-30,31,2):
        z=q+k*nn;x=np.clip(z[:,0],2,W-6).astype(int);y=np.clip(z[:,1],2,1076).astype(int);o.append(r[a,y,x])
    return q,np.array(o)          # offsets x points
if __name__=="__main__":
    print({q["name"]:list(q["keys"]) for q in m.values() if q["kind"]=="lash"})
    q=[v for v in m.values() if v.get("name")=="Lash 5"][0];f0=int(list(q["keys"])[0]);P=np.array(q["keys"][str(f0)])-[900,0];R=[]
    for f in range(42700,42717):
        p=carryP(P,f0,f);z,o=along(p,f);k=np.convolve(o.max(1)*0+o.mean(1),[1],"same");best=np.arange(-30,31,2)[o.mean(1).argmax()];c=o[14:17].max(0);print(f,"contrast on line x100: root %.1f middle %.1f tip %.1f"%tuple(100*c[s].mean() for s in(slice(0,8),slice(8,16),slice(16,24))),"| beside %.1f"%(100*np.median(np.abs(o))),"| best sideways shift",best)
        if f in(42700,42703,42706,42709,42711,42714):
            a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);C=p.mean(0);x0,y0=int(C[0])-90,int(C[1])-90;x0=max(x0,0);b=cv2.resize(a[y0:y0+180,x0:x0+190],None,fx=3.4,fy=3.4,interpolation=2);e=b.copy();cv2.polylines(e,[((p-[x0,y0]+.5)*3.4).astype(np.int32)],0,(94,224,94),2,16);cv2.putText(b,"%d (frame %d)"%(f,f-42699),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([b,e]))
    w=min(r.shape[1] for r in R);R=[r[:,:w] for r in R];cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
