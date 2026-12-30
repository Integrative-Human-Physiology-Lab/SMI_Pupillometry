# clump detector (#134): lashes (upper ends) of lash_all whose lines merge on the way down or end close together. A link must also show up in the neighbour frames (vote), so a single wrong crossing does not glue two clumps.
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
import lash_all as L
C_={};VN=[0]
def get(f):
    if f not in C_:
        r=L.versions(f);C_[f]=None if r is None else [o for o in r[0] if o["ok"] and len(o["q"])>=18]
    return C_[f]
def best(f):                       # per upper end its longest supported version
    B={}
    for o in get(f) or []:
        if o["root"] not in B or len(o["q"])>len(B[o["root"]]["q"]):B[o["root"]]=o
    return list(B.values())
def linked(p,q,d=9,e=16):          # lines run together over >=16 px of their lower half, or ends close and going the same way
    a=p[len(p)//2:];b=q[len(q)//2:];D=np.hypot(a[:,None,0]-b[None,:,0],a[:,None,1]-b[None,:,1]);t=(D.min(1)<d).sum()*2>=16 or (D.min(0)<d).sum()*2>=16
    u=p[-1]-p[-min(8,len(p))];v=q[-1]-q[-min(8,len(q))];c=u@v/(np.hypot(*u)*np.hypot(*v)+1e-6);return bool(t or (np.hypot(*(p[-1]-q[-1]))<e and c>.3))
def carry(q,f,h):                   # points of frame f in frame h
    if f==h:return q
    i,j=L.IX[f],L.IX[h]
    if not(L.V.G["state"][i] and L.V.G["state"][j]):return None
    q=q.astype(np.float32);a,b=L.V.field(2*i+1,q[None,:,0]+900,q[None,:,1]);u,v=L.V.field(2*j,a,b);assert u.shape==(1,len(q));return np.c_[u[0]-900,v[0]]
def clumps(f,nb=(-3,-2,-1,1,2,3),need=.5,vote=True):
    B=best(f);n=len(B)
    if not n:return B,[]
    W=np.eye(n);N=np.zeros((n,n));Y=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            if linked(B[i]["q"],B[j]["q"]):Y[i,j]+=1
            N[i,j]+=1
    if vote:
        for d in nb:
            h=f+d
            if L.CL.get(h)!=L.CL[f]:continue
            G=best(h);m=[]
            for o in B:
                q=carry(o["q"],f,h);k=None
                if q is not None and G:
                    s=[np.median(np.hypot(g["q"][:,None,0]-q[None,:len(q)//2,0],g["q"][:,None,1]-q[None,:len(q)//2,1]).min(0)) for g in G];k=int(np.argmin(s)) if min(s)<7 else None
                m.append(k)
            for i in range(n):
                for j in range(i):
                    if m[i] is None or m[j] is None or m[i]==m[j]:continue
                    N[i,j]+=1;Y[i,j]+=linked(G[m[i]]["q"],G[m[j]]["q"])
    VN[0]=N[np.tril_indices(n,-1)].mean() if n>1 else 0;lab=list(range(n))
    for i in range(n):
        for j in range(i):
            if N[i,j] and Y[i,j]/N[i,j]>=need:
                a,b=lab[i],lab[j];lab=[b if x==a else x for x in lab]
    return B,lab
if __name__=="__main__":
    H=json.load(open("detect/hairs.json"));NM="ABCDEF"
    for vote,need in((False,.5),(True,.3),(True,.5),(True,.7)):
        ok=[];miss=0;tot=0;nv=[]
        for f in map(int,H):
            B,lab=clumps(f,vote=vote,need=need);k={};nv.append(VN[0])
            for h in NM:
                p=np.array(H[str(f)][h][0])[:,:2]-[900,0];tot+=1
                if not B:miss+=1;continue
                s=[np.median(np.hypot(o["q"][:,None,0]-p[None,:,0],o["q"][:,None,1]-p[None,:,1]).min(0)) for o in B];i=int(np.argmin(s))
                if s[i]<7:k[h]=(i,lab[i])
                else:miss+=1
            for a in k:
                for b in k:
                    if a<b and k[a][0]!=k[b][0]:ok.append(((a in "ABC")==(b in "ABC"),k[a][1]==k[b][1]))
        ok=np.array(ok);s=ok[:,0]==1;print("vote",vote,need,"| frames voting per pair %.1f |"%np.mean(nv)," K/T lashes not found %.0f %% | same clump joined %.0f %% (%d pairs) | K joined to T %.0f %% (%d pairs)"%(100*miss/tot,100*ok[s,1].mean(),s.sum(),100*ok[~s,1].mean(),(~s).sum()),flush=True)
    T=[]
    for f in(50010,42613,42620,42640,42709,42721):
        B,lab=clumps(f);g=cv2.cvtColor(np.clip((L.rd(f"f/{f}.png")-8)*1.7,0,255).astype(np.uint8),8);z=cv2.resize(g,None,fx=2,fy=2,interpolation=2);d=z.copy();u=sorted(set(lab),key=lambda l:min(o["q"][:,0].mean() for o,x in zip(B,lab) if x==l));big=[l for l in u if lab.count(l)>1]
        for o,l in zip(B,lab):
            c=(150,150,150) if l not in big else tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(big.index(l)*67)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(d,[np.round(o["q"]*32).astype(np.int32)],False,c,3 if l in big else 1,16,4)
        y0=int(np.clip(np.median(L.lidband(f)[0][250:600])*2-130,0,1400));cv2.putText(d,"clip %d frame %d: %d clumps, grey = single"%(L.CL[f]+1,f,len(big)),(10,y0+600),0,1.1,(80,255,255),2);T.append(np.hstack([z,d])[y0:y0+630])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.55,fy=.55,interpolation=3))
