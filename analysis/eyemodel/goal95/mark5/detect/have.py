from lashes import *
def shifted(f,src=42716):
    I={g:i for i,(c,g) in enumerate(V.L)};o=[]
    for q in json.load(open("lines.json"))["lines"]:
        if q["frame"]!=src:continue
        P=np.array(q["pts"],np.float32)
        if f!=src:hx,hy=V.field(2*I[src]+1,P[:,:1],P[:,1:]);u,v=V.field(2*I[f],hx,hy);P=np.c_[u,v]
        o.append(dict(pts=P-[900,0],n=q["n"]))
    return o
if __name__=="__main__":
    f=int(sys.argv[1]);b=tuple(map(int,sys.argv[2].split(",")));z=float(sys.argv[3]);x0,y0,x1,y1=b;a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);p=cv2.resize(a[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);q=p.copy()
    for t in shifted(f):
        P=(t["pts"]-[x0,y0]+.5)*z;cv2.polylines(q,[P.astype(np.int32)],0,(60,160,255),2,16);cv2.putText(q,str(t["n"]),tuple(P[len(P)*2//3].astype(int)),0,.8,(80,255,255),2,16)
    for g in(p,q):
        for x in range((x0//50+1)*50,x1,50):cv2.putText(g,str(x),(int((x-x0)*z)-15,14),0,.5,(120,255,120),1,16);cv2.line(g,(int((x-x0)*z),18),(int((x-x0)*z),26),(120,255,120),1)
        for y in range((y0//50+1)*50,y1,50):cv2.putText(g,str(y),(2,int((y-y0)*z)+5),0,.5,(120,255,120),1,16)
    cv2.imwrite("nets/chk.png",np.vstack([p,q]))
