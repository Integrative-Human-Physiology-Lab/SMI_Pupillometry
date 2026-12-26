# tracks for every lash Valentin drew -> lines.json "tracks". From the nearest drawing outwards; stops (null) at the first frame where the lash is lost
from lashtrack import *
CL=[(49993,50049),(42609,42650),(42943,43008),(63449,63530),(42700,42738)];M=json.load(open("marks.json"));OUT={};R=[]
for id,q in M.items():
    if q["kind"]!="lash":continue
    K={int(k):rs(np.array(v)-[900,0],24) for k,v in q["keys"].items()};a,b=next(c for c in CL if c[0]<=min(K)<=c[1]);best={}
    for k,p in K.items():
        for d in(-1,1):
            f,z=k,p
            while a<=f+d<=b and f+d not in K:
                n,r=step(z,f,f+d);e=float(np.hypot(*(step(n,f+d,f)[0]-z).T).mean());f+=d;z=n
                if r<.8 or e>2:print("  %s from frame %d: lost at frame %d (match %.2f, back %.1f)"%(q["name"],k-a+1,f-a+1,r,e));break
                if f not in best or abs(f-k)<best[f][0]:best[f]=(abs(f-k),z)
    fr={str(f):((best[f][1]+[900,0]).round(1).tolist() if f in best else None) for f in range(a,b+1) if f not in K}
    OUT[id]={"keys":q["keys"],"f":fr};print(q["name"],"seen in frames",sorted([f-a+1 for f in best]+[f-a+1 for f in K]),flush=True)
    for f in sorted(best)[::max(1,len(best)//3)][:3]:
        p=best[f][1];C=p.mean(0);x0,y0=max(int(C[0])-90,0),max(int(C[1])-90,0);c=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8)[y0:y0+180,x0:x0+180];c=cv2.copyMakeBorder(c,0,180-c.shape[0],0,180-c.shape[1],0);u=cv2.resize(c,None,fx=2.4,fy=2.4,interpolation=2);e=u.copy();cv2.polylines(e,[((p-[x0,y0]+.5)*2.4).astype(np.int32)],0,(255,120,255),1,16);cv2.putText(u,"%s f%d"%(q["name"],f-a+1),(6,24),0,.7,(255,255,255),2);R+=[np.hstack([u,e])]
while len(R)%3:R.append(R[0]*0)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+3]) for i in range(0,len(R),3)]))
L=json.load(open("lines.json"));L["tracks"]=OUT;json.dump(L,open("detect/lines_tracks.json","w"))
