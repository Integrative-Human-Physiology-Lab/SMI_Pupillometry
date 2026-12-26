from have import *
m=json.load(open("marks.json"));f=int(sys.argv[1]);Vd={(q["line"],q["view"]):q for q in m.values() if q.get("kind")=="verdict"}
for q in Vd.values():print(q["line"],q["view"],"traced",q["traced"],"seen",q["seen"],q["says"])
I={g:i for i,(c,g) in enumerate(V.L)};R=[]
for g in [f]+[int(x) for x in sys.argv[2:]]:
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(g),170)),8);P=[]
    for t in json.load(open("lines.json"))["lines"]:
        if t["view"] not in("clip5","clip5_left"):continue
        p=np.array(t["pts"],np.float32)
        if t["frame"]!=g:u,v=V.field(2*I[t["frame"]]+1,p[:,:1],p[:,1:]);u,v=V.field(2*I[g],u,v);p=np.c_[u,v]
        P.append((t,p-[900,0]))
    y0=int(min(p[:,1].min() for _,p in P))-25;z=2.2;b=cv2.resize(a[y0:y0+330,0:787],None,fx=z,fy=z,interpolation=2);d=b.copy()
    for t,p in P:
        q=Vd.get((t["line"],t["view"]));c={"right":(120,224,126),"wrong":(80,80,255),"unsure":(208,208,208)}[q["says"]] if q else (60,160,255);k=((p-[0,y0]+.5)*z).astype(np.int32);cv2.polylines(d,[k],0,c,2,16);cv2.putText(d,"%s/%d"%(t["n"],t["line"]) if t["n"]=="?" else t["n"],tuple(int(v) for v in k[-1]),0,.5,c,1,16)
    cv2.putText(b,str(g),(8,26),0,.9,(255,255,255),2);R+=[b,d]
cv2.imwrite("nets/chk.png",np.vstack(R))
