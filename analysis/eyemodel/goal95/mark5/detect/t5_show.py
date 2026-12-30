import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from t5_where import *
f=42721;g=cv2.imread(f"f/{f}.png",0).astype(np.float32);_,d=dark(g);z=2;x0,y0,x1,y1=200,430,760,760
# the stripe: darkest ridge per row between x 300 and 440
R=[]
for y in range(585,665,4):
    r=cv2.GaussianBlur(d[y-3:y+4].mean(0)[None].astype(np.float32),(0,0),5)[0];c=392-(y-581)*(392-334)/79.;a=int(c)-28;i=a+int(r[a:a+57].argmax());R.append((i,y,r[i]-(r[max(i-32,0)]+r[i+32])/2))
R=np.array(R);print("stripe ridge (x, y, darker than both sides %):",[(int(a),int(b),round(100*c,1)) for a,b,c in R])
P=prongs(f);S=R[:,:2]
for la in("near","far"):
    for k in P:
        o=[]
        for hb in np.arange(2.3,7.6,.1):q=th(P[k],la,2.3,hb)-[900,0];q=q[np.isfinite(q).all(1)];o.append((np.mean([np.hypot(*(q-s).T).min() for s in S]),hb))
        m=min(o);print(la,"prong",k,"best tip height %.1f mm, %.1f px from the stripe"%(m[1],m[0]))
A=cv2.cvtColor(np.clip((g[:,:787]-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1];A=cv2.resize(A,None,fx=z,fy=z,interpolation=2);B=A.copy()
for k,p in P.items():
    cv2.polylines(B,[np.round((p-[900+x0,y0])*z).astype(np.int32)],False,(255,120,255),2,16);q=th(p,"near",2.3,5.);cv2.polylines(B,[np.round((q[np.isfinite(q).all(1)]-[900+x0,y0])*z).astype(np.int32)],False,(80,220,255),2,16)
    e=((q[-1]-[900+x0,y0])*z).astype(int);cv2.putText(B,{"18":"1","12":"2","19":"3"}[k],(e[0]-6,e[1]+26),0,.8,(80,220,255),2,16);e=((p[-1]-[900+x0,y0])*z).astype(int);cv2.putText(B,{"18":"1","12":"2","19":"3"}[k],(e[0]+6,e[1]+20),0,.8,(255,120,255),2,16)
for i in(A,B):cv2.ellipse(i,(int((363-x0)*z),int((621-y0)*z)),(112,42),126,0,360,(80,255,80),2,16)
for i,t in((A,"clip 5 frame 22: the stripe I mean"),(B,"pink = trident, yellow = where its shadow falls (lamp near, tips 5 mm high)")):cv2.putText(i,t,(8,24),0,.7,(0,0,0),4,16);cv2.putText(i,t,(8,24),0,.7,(255,255,255),2,16)
cv2.imwrite("nets/trident_shadow_clip5_frame22.png",np.vstack([A,B]))
