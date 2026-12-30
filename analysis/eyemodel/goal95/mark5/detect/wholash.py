# which lash throws the dark streak just left of the left trident shadow? trace the streak, then for every lash line of clip 5: best tip height + bend (top 1.36, lamp 1) that puts its shadow on the streak
import sys,json,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B
from scipy.optimize import least_squares
B.init();kt5,np,cv2,Q=B.kt5,B.np,B.cv2,B.kt5.Q;o=json.load(open("live.json"));f=o["frame"];print("screen",o["clip"],f-42699,o["shows"],(o.get("cast") or {}).get("eye"),json.dumps((o.get("cast") or {}).get("knobs")));f=f if f in B.PT else 42713
k=o["cast"]["knobs"] if o.get("cast") and o["cast"].get("knobs") and "L18" in o["cast"]["knobs"] else json.load(open("detect/valentin_fit_1228_0744.json"))["cast"]["knobs"];T5=json.load(open("detect/trident5.json"))
def cs(q,h0,h1,hm,up,L="near"):t=np.linspace(0,1,len(q));return kt5.cast(q,np.maximum(0,h0+(h1-h0)*t+4*t*(1-t)*hm),up,L)-[900,0]
e=k["L18"];left=cs(np.array(T5[str(f)]["18"]),e["h0"],e["h1"],e["hm"],e["up"]);D=np.mean([B.S[g][0] for g in range(f-2,f+3) if g in B.S],0) if 0 else B.S[f][0];ok=B.S[f][1]
# streak: per row, darkest place 12-75 px left of his left shadow
P=[]
for y in range(560,760,4):
    x0=np.interp(y,left[:,1],left[:,0]);xs=np.arange(int(x0)-75,int(x0)-11);v=np.where(ok[y,xs],cv2.GaussianBlur(D,(0,0),1.5)[y,xs],-9);i=int(v.argmax())
    if v[i]>1.5:P.append((xs[i],y,v[i]))
P=np.array(P)
if len(P)>4:
    m=np.abs(P[:,0]-np.polyval(np.polyfit(P[:,1],P[:,0],2),P[:,1]))<10;P=P[m]
print("streak points",len(P),P[::4].round(1).tolist())
C=[("K%d"%(i),B.PT[f][a:b]) for i,(a,b) in enumerate(zip(B.n[:-1],B.n[1:]))]+[("trident "+{"18":"left","?":"middle","19":"right"}[n],np.array(q)) for n,q in T5[str(f)].items()]
z=pickle.load(open("detect/clipset.pkl","rb")) if __import__("os").path.exists("detect/clipset.pkl") else None;print("clipset",type(z),(list(z.keys())[:8] if isinstance(z,dict) else ""))
json.dump(dict(frame=f,P=P.tolist(),left=left.tolist()),open("detect/streak.json","w"));R=[]
S=P[:,:2]
for n,q in C:
    if np.hypot(*(q[-1]-q[0]))<45:continue
    for L in("near","far","temporal"):
        def r(p,full=False):
            c=cs(q,1.36,p[0],p[1],p[2],L);c=c[np.isfinite(c).all(1)]
            if len(c)<5:return np.full(len(S)+3,60.)
            d=np.minimum(np.hypot(*(S[:,None]-c[None]).transpose(2,0,1)).min(1),60);return d if full else np.r_[d,(p[2]-.5)/1.5,p[1]/1.5,0]
        b=min((least_squares(r,[a,0,.5],bounds=([.2,-3,-3],[11,3,4]),diff_step=.03) for a in(2,4,6,9)),key=lambda s:s.cost);R.append((float(np.sqrt(np.mean(r(b.x,True)**2))),n,L,b.x.round(1).tolist(),q))
R.sort(key=lambda v:v[0])
for v in R[:12]:print("%.1f px  %s  lamp %s  tip, bend, lamp height %s"%v[:4],"line from",(v[4][0]-[900,0]).round().tolist(),"to",(v[4][-1]-[900,0]).round().tolist())
im=cv2.imread(f"v/shadowboost/{f}.png");g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),190)),8);I=[]
for w in(im,g):
    d=lambda q,c,t:cv2.polylines(w,[np.round(q[np.isfinite(q).all(1)]*16).astype(np.int32)],False,c,t,16,4);d(left,(120,255,120),1)
    for x,y in S:cv2.circle(w,(int(x),int(y)),2,(60,60,255),-1)
    for n,q in C:
        d(q-[900,0],(80,220,255) if n[0]=="K" else (217,122,255),1);cv2.putText(w,n.replace("trident ",""),tuple(int(a) for a in q[-1]-[900,0]),0,.45,(255,255,255),1,16)
    I.append(w[430:830,180:700])
cv2.imwrite("nets/chk.png",cv2.resize(np.hstack(I),None,fx=1.8,fy=1.8,interpolation=2))
