# does the placing depend on where it starts? same frame, 4 starts (whole fan shifted ~1.5 px, turned/stretched ~1 %). spread = fitting error on top of picture noise. then: does averaging the 4 make a lash steadier between frames 1-2 apart?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("us=[np.linspace")[0])
OA=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];HG=np.array([h for h in sorted(OA) if OA[h]["corr"]>=.7]);ep=np.r_[0,np.cumsum(np.diff(HG)>2)];n=np.bincount(ep);hs_=[int(h) for h,e in zip(HG,ep) if n[e]>=3];print("frames",len(hs_),flush=True)
r=np.random.default_rng(0);R={h:[] for h in hs_};K={h:[] for h in hs_}
for s in range(3):
    for i in range(0,len(hs_),12):
        hs=hs_[i:i+12];im=[cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0) for h in hs];cs=[]
        for h in hs:
            c=np.array(OA[h]["C"],float).copy();c[:2]+=r.normal(0,.01,(2,2));c[2]+=r.normal(0,1.5,2);cs.append(c)
        q=place(C,dict(m=G0["m"],C=cs),im,ini)
        for j,h in enumerate(hs):R[h].append([x[j] for x in q["X"]]);K[h].append(float(q["corr"][j]))
    print("start",s,flush=True);pickle.dump((R,K),open("detect/place_start.pkl","wb"))
pickle.dump((R,K),open("detect/place_start.pkl","wb"))
def side(x,y):t=np.gradient(y,axis=0);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];return ((x-y)*np.c_[-t[:,1],t[:,0]]).sum(1)
L=len(C);D_=np.array([[[np.abs(side(R[h][a][i],R[h][b][i])).mean() for i in range(L)] for a in range(3) for b in range(a)] for h in hs_])
print("same frame, different start: differ mean %.2f median %.2f, over 1 px in %.2f of cases"%(D_.mean(),np.median(D_),(D_>1).mean()));print("per lash",D_.mean((0,1)).round(2).tolist())
def rel(Xa,Xb,i):   # lash i between two frames after removing the motion of all OTHER lashes (affine)
    o=[k for k in range(L) if k!=i];A=np.concatenate([Xa[k] for k in o]);B=np.concatenate([Xb[k] for k in o]);Q=np.c_[A,np.ones(len(A))];w=np.ones(len(A))
    for _ in range(4):c=np.linalg.lstsq(Q*w[:,None],B*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(B-Q@c).T)/.7))
    return np.abs(side(np.c_[Xa[i],np.ones(len(Xa[i]))]@c,Xb[i])).mean()
M={h:[np.mean([q[i] for q in R[h]],0) for i in range(L)] for h in hs_};B={h:R[h][int(np.argmax(K[h]))] for h in hs_};O1={h:OA[h]["X"] for h in hs_}
for d in(1,2,5):
    p=[(h,h+d) for h in hs_ if h+d in R]
    for nm,T in(("old single placing",O1),("best match of 3",B),("average of 3",M)):v=np.array([[rel(T[a],T[b],i) for i in range(L)] for a,b in p]);print("%d frames apart (%d pairs), %-18s: mean %.2f median %.2f px"%(d,len(p),nm,v.mean(),np.median(v)))
print("DONE")
