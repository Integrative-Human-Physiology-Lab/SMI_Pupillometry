from snap import *
m=json.load(open("marks.json"));I={h:i for i,(c,h) in enumerate(V.L)};C=dict(lash=(94,224,94),clump=(60,216,255),shadow=(255,184,92));fs=sorted({int(k) for q in m.values() for k in q.get("keys",{})});R=[]
for q in m.values():print({k:v for k,v in q.items() if k not in("keys","pts")},{k:(len(v),np.round(v[0]).tolist(),np.round(v[len(v)//2]).tolist(),np.round(v[-1]).tolist()) for k,v in q.get("keys",{}).items()})
for f in fs:
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);z=2.4;x0,y0=0,400;b=cv2.resize(a[y0:800,x0:787],None,fx=z,fy=z,interpolation=2)
    for q in m.values():
        if str(f) in q.get("keys",{}):
            P=((np.array(q["keys"][str(f)])-[900+x0,y0]+.5)*z).astype(np.int32);cv2.polylines(b,[P],bool(q.get("closed",{}).get(str(f))),C[q["kind"]],2,16);cv2.putText(b,q["name"],tuple(int(v) for v in P[len(P)//2]),0,.7,(0,0,0),5,16);cv2.putText(b,q["name"],tuple(int(v) for v in P[len(P)//2]),0,.7,C[q["kind"]],2,16)
    cv2.putText(b,str(f),(8,28),0,1,(255,255,255),2,16);R.append(b)
if R:cv2.imwrite("nets/chk.png",np.vstack(R))
