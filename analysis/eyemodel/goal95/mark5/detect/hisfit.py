# Valentin's shadow as it is on their screen (live.json), drawn on the contrast view, and scored on every open frame
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B,re
B.init();kt5,np,cv2=B.kt5,B.np,B.cv2;o=json.load(open("live.json"));c=o["cast"];k=c["knobs"] or {};f=o["frame"];print({a:o[a] for a in("clip","frame","shows")},"eyeball",c.get("eye"),"moves",c["moves"],"lamp",c["lamp"],"\n",json.dumps(k))
new=c.get("eye")=="corrected";kt5.GE["T"][4]=[-2.27,-.49,0] if new else [.5132816850235433,-.48711946697064357,0]
p=[k["K"][a] for a in("h0","h1","hm","ht","up")];print("K darkness %.2f in clear view %.2f (frames 10-24)"%B.score(p,k["lamp"],B.FR),"| moved -60 -40 -20 20 40 60:",[round(float(B.score(p,k["lamp"],B.FR,False,(d,0))[0]),2) for d in(-60,-40,-20,20,40,60)],"| up/down 25:",[round(float(B.score(p,k["lamp"],B.FR,False,(0,d))[0]),2) for d in(-25,25)])
print("per frame",[(g-42699,round(float(B.score(p,k["lamp"],[g])[0]),1)) for g in B.FR])
T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"));im0=cv2.imread(f"v/shadowboost/{f}.png");im=im0.copy();dr=lambda q,c_,w:cv2.polylines(im,[np.round((q[np.isfinite(q).all(1)]-[900,0])*16).astype(np.int32)],False,c_,w,16,4)
if f in B.PT:
    s=kt5.cast(B.PT[f],np.maximum(0,p[0]+(p[1]-p[0])*B.U[:,1]+4*B.U[:,1]*(1-B.U[:,1])*p[2]+(B.U[:,0]-.5)*p[3]),p[4],k["lamp"])
    for a,b in zip(B.n[:-1],B.n[1:]):dr(B.PT[f][a:b],(80,220,255),1);dr(s[a:b],(230,240,95),2)
if str(f) in T5 and "L19" in k:
    for n in("18","?","19"):
        e=k["L"+n];q=np.array(T5[str(f)][n]);m=len(q)-1
        if n=="19" and n in X[str(f)]:q=np.vstack([q,X[str(f)][n]])
        M_=len(q)-1 if new else m;t=np.arange(len(q))/M_;dr(q,(217,122,255),1);dr(kt5.cast(q,np.maximum(0,e["h0"]+(e["h1"]-e["h0"])*t+4*t*(1-t)*e["hm"]),e["up"],k["lamp"]),(120,255,120),2)
cv2.imwrite("nets/chk.png",cv2.resize(np.hstack([im0[380:900,:787],im[380:900,:787]]),None,fx=1.25,fy=1.25,interpolation=2))
