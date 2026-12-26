from snap import *
m=json.load(open("marks.json"));I={h:i for i,(c,h) in enumerate(V.L)}
for k,q in m.items():
    if q.get("kind")!="lash":continue
    f=int(list(q["keys"])[0]);P=np.array(q["keys"][str(f)])-[900,0];p,e=snap(f,P);print(q["name"],f,"ends",P[0].round(),P[len(P)//2].round(),P[-1].round(),"moved",round(e,1))
    for t in json.load(open("lines.json"))["lines"]:
        if t["frame"] not in(42704,42716):continue
        L=np.array(t["pts"],np.float32);u,v=V.field(2*I[t["frame"]]+1,L[:,:1],L[:,1:]);u,v=V.field(2*I[f],u,v);L=rs(np.c_[u,v]-[900,0],100);d=np.hypot(*(rs(p,60)[:,None]-L[None]).transpose(2,0,1)).min(1)
        if (d<8).mean()>.3:print("  overlaps",t["n"],t["frame"],"share",round((d<8).mean(),2),"dist",d[d<8].mean().round(1))
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);x0,y0=max(int(P[:,0].min())-60,0),int(P[:,1].min())-40;z=5;b=cv2.resize(a[y0:int(P[:,1].max())+50,x0:int(P[:,0].max())+60],None,fx=z,fy=z,interpolation=2);r=b.copy()
    for g,c in((P,(94,224,94)),(p,(60,160,255))):cv2.polylines(r,[((g-[x0,y0]+.5)*z).astype(np.int32)],0,c,2,16)
    cv2.imwrite("nets/chk.png",np.hstack([b,r]))
