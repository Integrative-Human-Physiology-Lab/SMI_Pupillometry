from visible import *
t=json.load(open("_test/lines.json"))["tracks"];R=[]
for i,v in t.items():
    for k,c in v["clean"].items():
        f=int(k);p=np.array(v["keys"][k])-[900,0];w=np.array(c)-[900,0];a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);C=p.mean(0);x0,y0=max(int(C[0])-90,0),max(int(C[1])-90,0);u=cv2.resize(a[y0:y0+180,x0:x0+180],None,fx=2.8,fy=2.8,interpolation=2);e=u.copy()
        for z,cc in((p,(94,224,94)),(w,(255,120,255))):cv2.polylines(e,[((z-[x0,y0]+.5)*2.8).astype(np.int32)],0,cc,1,16)
        cv2.putText(u,"%s f%d"%(m[i]["name"],f-42699),(6,24),0,.7,(255,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in range(0,8,2)]))
