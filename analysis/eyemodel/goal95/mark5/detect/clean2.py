from clean import *;from lashtrack import step
q=[v for v in m.values() if v.get("name")=="Lash 5"][0];K={int(k):np.array(v)-[900,0] for k,v in q["keys"].items()};R=[];f=42709
for src in(42710,42711):
    z=clean(K[src],src,R=9)[0];z=rs(z,24);g=src
    while g>f:z,r=step(z,g,g-1);g-=1;z=rs(clean(z,g,R=5)[0],24);print(src,"->",g,"match %.2f"%r)
    w,s=clean(z,f,R=6);print("  net under line %.2f"%s);a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);N=cv2.cvtColor(cv2.imread(D+f"v/lashnet/{f}.png",0),8);C=K[f].mean(0);x0,y0=int(C[0])-90,int(C[1])-100;o=[]
    for G_ in(a,N):
        u=cv2.resize(G_[y0:y0+180,x0:x0+190],None,fx=4,fy=4,interpolation=2);v=u.copy();cv2.polylines(v,[((w-[x0,y0]+.5)*4).astype(np.int32)],0,(255,120,255),1,16);o+=[u,v]
    R.append(np.hstack(o))
cv2.imwrite("nets/chk.png",np.vstack(R))
