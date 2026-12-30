# clump detector v2: two lashes are one clump if they share more than SH of their length (within 7 px), averaged over the frames within +-NB. View v/clumplines/<frame>.png
import sys,json,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,clumps as C,lash_all as L
SH=.10;NB=8                  # SH put between the K pairs (>= .19) and the cross pairs (<= .04) of clip 2: chosen on clip 2
def ov(p,q):D=np.hypot(p[:,None,0]-q[None,:,0],p[:,None,1]-q[None,:,1])<7;return max(D.any(1).mean(),D.any(0).mean())
def clumps(f,nb=NB,sh=SH):
    B=C.best(f);up=L.lidband(f)[0];B=[o for o in B if np.mean(o["q"][:,1]>np.interp(o["q"][:,0],np.arange(787),up)-5)>.6];n=len(B);S=np.zeros((n,n));N=np.zeros((n,n))
    for d in range(-nb,nb+1):
        h=f+d
        if L.CL.get(h)!=L.CL[f]:continue
        G=C.best(h);m=[]
        if not G:continue
        for i,o in enumerate(B):
            if d==0:m.append(next(j for j,g in enumerate(G) if g["root"]==o["root"]));continue
            q=C.carry(o["q"],f,h)
            if q is None:m.append(None);continue
            p=q[:max(len(q)//2,4)];s=[np.median(np.hypot(g["q"][:,None,0]-p[None,:,0],g["q"][:,None,1]-p[None,:,1]).min(0)) for g in G];m.append(int(np.argmin(s)) if min(s)<6 else None)
        for i in range(n):
            for j in range(i):
                if m[i] is None or m[j] is None or m[i]==m[j]:continue
                N[i,j]+=1;S[i,j]+=ov(G[m[i]]["q"],G[m[j]]["q"])
    lab=list(range(n))
    for i in range(n):
        for j in range(i):
            if N[i,j] and S[i,j]/N[i,j]>sh:a,b=lab[i],lab[j];lab=[b if x==a else x for x in lab]
    return B,lab
def draw(f):
    B,lab=clumps(f);o=np.zeros((1080,960,3),np.uint8);o[:,:787]=cv2.cvtColor(np.clip((L.rd(f"f/{f}.png")-8)*1.45,0,255).astype(np.uint8),8);u=sorted([l for l in set(lab) if lab.count(l)>1],key=lambda l:min(q["q"][:,0].mean() for q,x in zip(B,lab) if x==l));C2=[(60,60,255),(60,230,60),(255,150,40),(40,210,255),(255,80,220),(230,230,40)]
    for q,l in zip(B,lab):cv2.polylines(o,[np.round(q["q"]*16).astype(np.int32)],False,C2[u.index(l)%6] if l in u else (190,190,190),2 if l in u else 1,16,4)
    return o,len(u),len(B)
if __name__=="__main__":
    H=json.load(open("detect/hairs.json"));R=[]
    for f in map(int,H):
        B,lab=clumps(f);k={}
        for h in "ABCDEF":
            p=np.array(H[str(f)][h][0])[:,:2]-[900,0]
            if not B:continue
            s=[np.median(np.hypot(o["q"][:,None,0]-p[None,:,0],o["q"][:,None,1]-p[None,:,1]).min(0)) for o in B];i=int(np.argmin(s))
            if s[i]<7:k[h]=i
        for a in k:
            for b in k:
                if a<b and k[a]!=k[b]:R.append((a+b,lab[k[a]]==lab[k[b]]))
    g=lambda P:"%.0f %% (%d)"%(100*np.mean([v for p,v in R if p in P]),sum(p in P for p,_ in R));print("joined: inside K",g(("AB","AC","BC")),"| inside T",g(("DE","DF","EF")),"| K with T",g(("AD","AE","AF","BD","BE","BF","CD","CE","CF")),flush=True)
    os.makedirs("v/clumplines",exist_ok=True);n={}
    for c,f in L.V.L:o,k,m=draw(f);cv2.imwrite(f"v/clumplines/{f}.png",o);n.setdefault(c+1,[]).append((k,m))
    print("clip: clumps, lashes per frame (median)",{c:np.median(v,0).tolist() for c,v in n.items()})
    T=[cv2.imread(f"v/clumplines/{f}.png")[330:830,:787] for f in(50010,50030,42613,42620,42640,42709,42721,42730)];cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+2]) for i in(0,2,4,6)]))
