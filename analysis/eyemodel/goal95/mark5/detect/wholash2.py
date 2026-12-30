import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B
from scipy.optimize import least_squares
B.init();kt5,np,cv2,Q=B.kt5,B.np,B.cv2,B.kt5.Q;f0=42715
g0=np.array([(409,572),(399,591),(390,611),(374,627),(358,644),(338,653)],float)          # read off the contrast view, frame 16-17
t=np.linspace(0,1,40);G=np.c_[np.interp(t,np.linspace(0,1,6),g0[:,0]),np.interp(t,np.linspace(0,1,6),g0[:,1])]
def ridge(f):   # settle on the darkest place across the streak, +-12 px, smooth
    D=cv2.GaussianBlur(B.S[f][0],(0,0),2);d=np.gradient(G,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];N=np.c_[-d[:,1],d[:,0]];s=np.arange(-12,13);V=np.array([[D[int(round(p[1]+k*n[1])),int(round(p[0]+k*n[0]))] for k in s] for p,n in zip(G,N)]);V=cv2.GaussianBlur(V.astype(np.float32),(1,9),2.5);i=V.argmax(1);c=np.polyfit(t,s[i],3);return G+np.polyval(c,t)[:,None]*N,V.max(1).mean()
fr=[f for f in range(42709,42724)];SS={f:ridge(f) for f in fr};print("streak darkness by frame",{f-42699:round(float(v[1]),1) for f,v in SS.items()});S=np.median([SS[f][0] for f in range(42711,42722)],0);print("streak",S[::8].round().tolist(),"spread px %.1f"%np.mean([np.hypot(*(SS[f][0]-S).T).mean() for f in range(42711,42722)]))
P=lambda i,f:B.PT[f][B.n[i]:B.n[i+1]];T5=json.load(open("detect/trident5.json"))
def jn(*a):
    q=np.vstack(a);d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];k=np.r_[True,np.diff(d)>.01];s=np.linspace(0,d[-1],50);return np.c_[np.interp(s,d[k],q[k,0]),np.interp(s,d[k],q[k,1])]
def cand(f):
    ends={i:(P(i,f)[0]-[900,0],P(i,f)[-1]-[900,0]) for i in range(len(B.n)-1)}
    return ends,{"K right strand (K9+K8)":jn(P(9,f),P(8,f)),"K right strand + tail (K9+K8+K7)":jn(P(9,f),P(8,f),P(7,f)),"K left edge + tail":jn(P(0,f) if P(0,f)[0][1]<P(10,f)[0][1] else P(10,f),P(4,f),P(7,f)),"left trident":np.array(T5[str(f)]["18"]),"middle trident":np.array(T5[str(f)]["?"]),"right trident":np.array(T5[str(f)]["19"])}
e,_=cand(f0);print({k:[a.round().tolist(),b.round().tolist()] for k,(a,b) in e.items()})
R=[]
for n in cand(f0)[1]:
    for L in("near","far","temporal"):
        q=cand(f0)[1][n]
        def cs(p,q=q,m=50):s=np.linspace(0,1,len(q));return kt5.cast(q,np.maximum(.05,1.36+(p[0]-1.36)*s+4*s*(1-s)*p[1]),p[2],L)-[900,0]
        def r(p,full=False):
            c=cs(p);c=c[np.isfinite(c).all(1)]
            if len(c)<8:return np.full(len(S)+3,60.)
            d=np.minimum(np.hypot(*(S[:,None]-c[None]).transpose(2,0,1)).min(1),60);tip=max(0,np.hypot(*(c[-1]-S[-1]))-25)/10
            return d if full else np.r_[d,(p[2]-.5)/.5,p[1],tip]
        b=min((least_squares(r,[a,h,.5],bounds=([.2,-3,-3],[11,3,4]),diff_step=.03) for a in(2,3,4,6,9) for h in(-.7,.5)),key=lambda s:s.cost);R.append((float(np.sqrt(np.mean(r(b.x,True)**2))),n,L,b.x.round(1).tolist(),cs(b.x),q))
R.sort(key=lambda v:v[0])
for v in R:print("%.1f px | %s | lamp %s | tip, bend, lamp height %s | shadow end %s"%(v[0],v[1],v[2],v[3],v[4][-1].round().tolist()))
I=[]
for v in [x for x in R if x[2]=="near"][:3]:
    w=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f0}.png",0),190)),8) if 0 else cv2.imread(f"v/shadowboost/{f0}.png");d=lambda q,c,t:cv2.polylines(w,[np.round(q[np.isfinite(q).all(1)]*16).astype(np.int32)],False,c,t,16,4);d(v[5]-[900,0],(80,220,255),2);d(v[4],(230,240,95),2);d(S,(60,60,255),1);w=w[430:830,250:700].copy();cv2.putText(w,"%s %.1f px"%(v[1],v[0]),(6,392),0,.5,(255,255,255),1,16);I.append(w)
cv2.imwrite("nets/chk.png",cv2.resize(np.hstack(I),None,fx=1.4,fy=1.4,interpolation=2))
