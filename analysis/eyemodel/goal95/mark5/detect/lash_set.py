# one list: traces from ALL openings + the 42 confirmed. longest first claims its pixels (Vid2Curve Model.cpp:485-553); of a later one only the parts that are > 2.2 px from a nearly parallel claimed line stay (>= 14 px)
import pickle
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_jump.py").read();s=s[:s.index("TA=trace(VA)")];exec(s)
from scipy.spatial import cKDTree
V=(VA*len(a)+VB*len(b))/ne;NV=(NA*len(a)+NB_*len(b))/ne;TR=trace(V);TN=trace(NV);print("traces from all openings %d, jumps in %d | scrambled %d"%(len(TR),sum(j>0 for _,j in TR),len(TN)))
def rs(x,n=1.):
    x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
bright=cv2.GaussianBlur(known.astype(np.float32),(0,0),14)
pool=[("trace",rs(gf(x+lo,2.5,axis=0,mode="nearest"))) for x,_ in TR]+[("22",rs(c)) for c in C]+[("20",rs(c)) for c in CN];pool=[q for q in pool if len(q[1])>=14];pool.sort(key=lambda q:-len(q[1])*(1 if q[0]!="20" else .9))
dirn=lambda x:(lambda d:np.arctan2(d[:,1],d[:,0]))(np.gradient(gf(x,2,axis=0,mode="nearest"),axis=0))
P=np.zeros((0,2));TH=np.zeros(0);K_=[]
for nm,x in pool:
    th=dirn(x);free=np.ones(len(x),bool)
    if len(P):
        t=cKDTree(P)
        for i,js in enumerate(t.query_ball_point(x,2.2)):
            if js:dt=np.abs((TH[js]-th[i]+np.pi/2)%np.pi-np.pi/2);free[i]=not (dt<.45).any()
    i=0
    while i<len(x):
        if not free[i]:i+=1;continue
        j=i;g_=0
        while j+1<len(x) and (free[j+1] or g_<4):j+=1;g_=0 if free[j] else g_+1
        while not free[j]:j-=1
        if j-i+1>=14:K_.append((nm,x[i:j+1]));P=np.r_[P,x[i:j+1]];TH=np.r_[TH,th[i:j+1]]
        i=j+1
K_=sorted(K_,key=lambda q:q[1][:,0].mean());from collections import Counter
print("ONE LIST: %d pieces, from"%len(K_),dict(Counter(n for n,_ in K_)),"| lengths",sorted([len(x) for _,x in K_],reverse=True));pickle.dump(dict(S=[x for _,x in K_],src=[n for n,_ in K_]),open("detect/lash_set.pkl","wb"))
T_=cKDTree(P);print("confirmed 42 covered: %.2f of their length within 2.5 px"%np.mean(np.concatenate([T_.query(np.asarray(c,float))[0]<2.5 for c in C+CN])))
h=62200;X=np.concatenate(OUT[h]["X"]);c=np.linalg.lstsq(np.c_[A,np.ones(len(A))],X,rcond=None)[0];I=cv2.createCLAHE(3,(6,6)).apply(cv2.imread(f"fresh2/{h}.png",0));x0,y0=(X.min(0)-40).astype(int).clip(0);Z=2.6;B=cv2.cvtColor(cv2.resize(I[y0:y0+330,x0:x0+560],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
for i,(n,x) in enumerate(K_):col=cv2.cvtColor(np.uint8([[[int(i*67)%180,190,255]]]),cv2.COLOR_HSV2BGR)[0,0];q=(np.c_[x,np.ones(len(x))]@c-[x0,y0])*Z;cv2.polylines(B,[(q*8).round().astype(np.int32)],False,tuple(int(v) for v in col),1,cv2.LINE_AA,3);cv2.putText(B,str(i),tuple(int(v) for v in q[len(q)//2]+[3,0]),0,.42,tuple(int(v) for v in col),1,cv2.LINE_AA)
cv2.imwrite("nets/lash_set.png",B)
