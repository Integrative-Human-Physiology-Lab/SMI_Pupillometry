from export2 import *
import re
L={}
for l in open("../lid_line/valentin_lid_raw.txt",encoding="utf8"):
    i=l.find("{")
    if i<0:continue
    try:d=json.loads(l[i:])
    except Exception:continue
    d=d.get("data",d)
    if isinstance(d,dict) and "pts" in d and len(d["pts"])>1:L[d["frame"]]=np.array(d["pts"],float)-[900,0]
print(len(L),"lines");json.dump({k:(v+[900,0]).tolist() for k,v in L.items()},open("../lid_line/valentin_lid.json","w"))
C=pickle.load(open("lidskin.pkl","rb"));ref=C[42966]
A={f:cv2.estimateAffine2D(C[f].astype(np.float32),ref.astype(np.float32),ransacReprojThreshold=9)[0] for f in C};ap=lambda M,p:p@M[:,:2].T+M[:,2]
W={f:ap(A[f],L[f]) for f in L}   # all drawn lines in skin-fixed (42966) coordinates
u=np.array([.86,.51]);n=np.array([-.51,.86]);c0=np.array([560.,420.])   # along lid, across lid (down)
S={f:np.stack([(W[f]-c0)@u,(W[f]-c0)@n],1) for f in W}
raw={f:np.stack([(L[f]-c0)@u,(L[f]-c0)@n],1) for f in L}
for f in S:print(f,"along %.0f..%.0f"%(S[f][0,0],S[f][-1,0]),"across at mid: skin-fixed %.1f | raw %.1f"%(S[f][20,1],raw[f][20,1]))
def fit(fs,deg=2,wt=1):
    X=np.vstack([S[f] for f in fs]);w=np.ones(len(X))
    for _ in range(8):
        p=np.polyfit(X[:,0]/100,X[:,1],deg,w=w);r=X[:,1]-np.polyval(p,X[:,0]/100);w=1/np.sqrt(1+(r/4)**2)
    return p,r
ok=[f for f in S if S[f][:,0].max()>-120]
p,r=fit(ok);print("one line in skin coordinates: residual median %.1f px, 90%% %.1f"%(np.median(abs(r)),np.quantile(abs(r),.9)))
e=[];er=[]
low=[f for f in ok if f<=42957];high=[f for f in ok if f>=42960]
for a,b,t in((high,low,"high -> low"),(low,high,"low -> high")):
    q,_=fit(a,1);x=[]
    X=np.vstack([S[f] for f in a]);lo,hi=np.quantile(X[:,0],[.02,.98])
    for f in b:
        k=(S[f][:,0]>lo-15)&(S[f][:,0]<hi+15)
        if k.any():x+=[np.median(S[f][k,1]-np.polyval(q,S[f][k,0]/100))]
    R=np.vstack([raw[f] for f in a]);qr=np.polyfit(R[:,0]/100,R[:,1],1);xr=[np.median(raw[f][:,1]-np.polyval(qr,raw[f][:,0]/100)) for f in b]
    print(t,"offset per frame",np.round(x,1),"median %.1f px | without lid motion median %.1f"%(np.median(x),np.median(xr)))
pickle.dump(dict(W=W,S=S,p=p,A=A),open("lidfit.pkl","wb"))
R=[]
for g in (42950,42952,42954,42956,42957,42959,42961,42966):
    v=np.clip(full_raw(2,g),0,195).astype(np.float32)/195*255;z=cv2.cvtColor(cv2.resize(v.astype(np.uint8)[320:700,370:770],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    s=np.linspace(-150,260,80);w=c0+s[:,None]*u+np.polyval(p,s/100)[:,None]*n;q=(w-A[g][:,2])@np.linalg.inv(A[g][:,:2]).T
    cv2.polylines(z,[((q-[370,320])*2).astype(int)],False,(255,200,60),2,16);cv2.polylines(z,[((L[g]-[370,320])*2).astype(int)],False,(60,216,255),3,16);cv2.putText(z,str(g),(560,40),0,1,(255,255,255),2);R.append(z)
cv2.imwrite("lidfit.png",np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]))
