# move a rough stroke onto the lash line: cheapest path through the lash network + dark ridge picture, inside a corridor around the stroke
from have import *;from skimage.graph import route_through_array
def snap(f,P,wide=9):
    P=np.array(P,float);n=cv2.imread(D+f"v/lashnet/{f}.png",0).astype(np.float32)/255;l,_=logim(im(f));r=np.max([cv2.filter2D(l,cv2.CV_32F,K2[2.4,t],borderType=1) for t in TH],0)
    q=np.clip(n/.6,0,1)*.6+np.clip(r/.1,0,1)*.6;z=np.ones(n.shape,np.uint8);cv2.polylines(z,[P.round().astype(np.int32)],0,0,1);d=cv2.distanceTransform(z,cv2.DIST_L2,5);c=1/(.05+q**2)+(d/4)**2;c[d>wide]=1e4
    R=rs(P,max(len(P),2));path,_=route_through_array(c,tuple(R[0].round().astype(int)[::-1]),tuple(R[-1].round().astype(int)[::-1]),geometric=True);p=np.array(path)[:,::-1].astype(np.float32)
    p=np.c_[[np.convolve(np.pad(p[:,i],6,mode="edge"),np.ones(13)/13,"valid") for i in(0,1)]].T;m=max(8,len(p)//6);o=rs(p,m);return o,float(np.hypot(*(o[:,None]-rs(P,200)[None]).transpose(2,0,1)).min(1).mean())
G=dict(A=[(17,500),(12,530),(15,560),(14,600),(11,632)],B=[(60,487),(60,520),(62,560),(75,590),(85,620),(88,632)],C=[(118,498),(105,518),(95,550),(92,590),(86,625)],D=[(152,508),(148,540),(135,570),(122,595),(110,612),(96,624)],E=[(135,570),(121,600),(122,620),(127,648)],F=[(160,545),(157,590),(155,642)],G=[(198,510),(200,550),(205,595),(213,640)],H=[(228,508),(227,560),(222,590),(214,640)],I=[(232,512),(242,550),(252,585),(268,607),(285,600),(300,572),(312,550)],J=[(272,508),(280,540),(275,590)],K=[(285,610),(298,640),(312,660)])
if __name__=="__main__":
    f=42704;o=[]
    for k,P in G.items():p,e=snap(f,P);o.append(dict(line=100+len(o),n=k,view="clip5_left",frame=f,add=1,pts=(p+[900,0]).round(1).tolist()));print(k,round(e,1),end=" ")
    json.dump(o,open("detect/new_42704.json","w"))
    P=[]
    for g in(f,42716):
        I={h:i for i,(c,h) in enumerate(V.L)};a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(g),170)),8);z=3.6;y0=440 if g!=f else 470;b=cv2.resize(a[y0:y0+230,0:400],None,fx=z,fy=z,interpolation=2)
        for t in o:
            p=np.array(t["pts"],np.float32)
            if g!=f:u,v=V.field(2*I[f]+1,p[:,:1],p[:,1:]);u,v=V.field(2*I[g],u,v);p=np.c_[u,v]
            p=(p-[900,y0]+.5)*z;cv2.polylines(b,[p.astype(np.int32)],0,(60,160,255),2,16);cv2.putText(b,t["n"],tuple(p[len(p)//2].astype(int)),0,.8,(80,255,255),2,16)
        P.append(b)
    cv2.imwrite("nets/chk.png",np.vstack(P))
