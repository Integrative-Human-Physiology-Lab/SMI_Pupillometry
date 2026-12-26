"""Valentin, by eye: lash X (lash 8) = raw (1491,516) in 56292 and about (1511,476) in 56295. Is that line h74 at 42966, by the map already made (events.pkl, hop 56295 -> 42966)? CPU only, nothing steered"""
from gc_number import *
E=pickle.load(open(OUT+"events.pkl","rb"))[56293]; h=[x for x in E if x["a"]==56295 and x["b"]==42966][0]; h["F"]=h["F"].astype(np.float32); h["G"]=h["G"].astype(np.float32); h["B"]=np.asarray(h["B"]); Z["last"]=[h]
r_=mk(42966,"R"); HI["R"]=resample(r_+([235,0] if r_[:,0].max()<1500 else [0,0]))
d=pickle.load(open(OUT+"trace_KP56295_P56295.pkl","rb")); L={i:resample(np.asarray(p,float))+[1100,200] for i,(p,c) in enumerate(zip(d["P"],d["con"])) if len(p)>=15 and np.median(c)>=4}
X=np.array([[1511,476.]]); c=sorted((float(np.linalg.norm(P-X,axis=1).min()),i,len(P)) for i,P in L.items())[:5]; print("lines nearest (1511,476) in 56295 [px, line, length]",[(round(a,1),i,n) for a,i,n in c])
x2=carry(X,Z["last"]); print("the point itself lands at",x2.round(1),"nearest high lines",sorted((round(float(np.linalg.norm(q-x2,axis=1).min()),1),k) for k,q in HI.items())[:4])
S=[np.array([np.cos(a),np.sin(a)])*r for r in (8,14,20) for a in np.arange(8)*np.pi/4]
for _,i,n in c[:4]:
    q,ok=land(L[i],"last"); t=sorted((round(a,1),round(o,2),k) for k,x in HI.items() for a,o in [beside(q[ok],x)] if o>=.4)[:3] if ok.sum()>=8 else []; dec=np.mean([beside(land(L[i]+s,"last")[0],HI["h74"])[0]<=3 for s in S]); print("line",i,"ends",L[i][0].round(),L[i][-1].round(),"loop ok",round(float(ok.mean()),2),"-> [px, share beside, line]",t,"| moved lines within 3 px of h74:",round(float(dec),2))
import gc_routes as GR_
im5=slow(56295); im5=im5 if im5.shape[1]>1500 else np.pad(im5,((0,0),(900,0))); a=pan(im5,1290,330,394,270,3,[(i,L[i]) for _,i,_ in c[:4]],"56295"); cv2.circle(a,(int((1511-1290+.5)*3),int((476-330+.5)*3)),7,(255,255,255),2); b=pan(raw(2,42966),1290,300,394,270,3,[(i,land(L[i],"last")[0]) for _,i,_ in c[:4]]+[(74,HI["h74"])],"42966: carried lines and h74")
cv2.imwrite(OUT+"REVIEW/lashX_56295_42966.png",np.vstack([np.hstack([pan(im5,1290,330,394,270,3,ttl="56295"),a]),np.hstack([pan(raw(2,42966),1290,300,394,270,3,ttl="42966"),b])]))
