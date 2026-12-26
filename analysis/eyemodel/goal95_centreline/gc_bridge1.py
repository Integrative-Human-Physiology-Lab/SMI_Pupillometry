"""quarter-resolution search of bridge frames: lash band of 42957 and of 42960 against every allowed frame with lid angle 10.5-16.5 -> bridge_q4.json (best frame per event)"""
from gc_tie import BD,np,cv2,json,OUT
LM="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; Q=np.load(LM+"fullrec/q4_gray.npy",mmap_mode="r"); phi=np.load(LM+"closure/lid_phi.npy"); n=len(phi); g=np.arange(n)
ok=(g//9000%2==0)&~((g>=62560)&(g<=63640))&~((g>=66520)&(g<=66696))&(phi>10.5)&(phi<16.5)
for a,b in ((1814,1834),(18140,18200),(43380,43430),(56600,56660),(62380,62420),(42900,43010)): ok&=~((g>=a)&(g<=b))
def hq(a): a=np.minimum(a.astype(np.float32),190); b=cv2.GaussianBlur(a,(0,0),2.5); s=np.sqrt(cv2.GaussianBlur((a-b)**2,(0,0),4))+2; return (a-b)/s
T={}
for f,sy in ((42957,(1.,)),(42960,(1.,))):
    P=BD[f]/4; x0,y0=np.floor(P.min(0)).astype(int); x1,y1=np.ceil(P.max(0)).astype(int); w=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(w,[np.round(P-[x0,y0]).astype(np.int32)],1); T[f]=(hq(Q[f])[y0:y1,x0:x1],w.astype(np.float32),x0,y0)
L=[]
for i in np.flatnonzero(ok):
    h=hq(Q[i]); r=[]
    for f,(t,w,x0,y0) in T.items():
        a,b=max(x0-35,0),max(y0-35,0); q=cv2.matchTemplate(h[b:y0+t.shape[0]+35,a:min(x0+t.shape[1]+35,421)],t,cv2.TM_CCORR_NORMED,mask=w); q=q[np.isfinite(q)]; r.append(float(q.max()))
    L.append((int(i),*r,float(phi[i])))
L.sort(key=lambda l:-min(l[1],l[2])); E=[]
for l in L:
    if all(abs(l[0]-e[0])>60 for e in E): E.append(l)
print("frames",len(L),"events",len(E)); [print(e[0],"low %.2f high %.2f angle %.1f"%e[1:]) for e in E[:45]]; json.dump(E[:60],open(OUT+"bridge_q4.json","w"))
