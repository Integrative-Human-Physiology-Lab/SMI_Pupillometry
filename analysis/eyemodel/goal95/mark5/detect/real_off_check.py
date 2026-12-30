import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from real_off import *
X=[np.asarray(x,float) for x in pickle.load(open("detect/strand_em.pkl","rb"))["clip"]["X"]];F=[int(f) for f in pickle.load(open("detect/strand_all.pkl","rb"))["G0"]["F"]];V=json.load(open("../../lashview/lines_before_tracked.json"));nm=V["names"];kd=V["kind"]
def show(n,P):
    P=np.array(P);
    for w in(8,4):
        g=P[(P[:,3]>40)&(abs(P[:,2])<=w)];print("  %-34s within +-%d: n %d, median %.2f, under 1 px %.2f, under 2 px %.2f"%(n,w,len(g),np.median(abs(g[:,2])),(abs(g[:,2])<1).mean(),(abs(g[:,2])<2).mean()))
R_=rule();E_={}
for f in F[1::2]:E_[f]=lashmap((f,cv2.imread(f"f/{f}.png",0),R_))[1].astype(np.float32)
print("clip 1 frames",len(E_),"(odd ones not used to learn the map)")
P=[];Q=[];S=[]
for t,f in enumerate(F):
    if f in E_ and t%2:
        l=[x[t] for x in X];P+=off(l,E_[f]);Q+=off([x+3*nrm(x) for x in l],E_[f])
        if f in G:S+=off(G[f],E_[f])
show("clip 1, lines fitted per frame",P);show("same lines moved 3 px on purpose",Q);show("clip 1, flat list R0-R21",S) if S else print("clip 1 not in list frames")
r=pickle.load(open(T+"real_off.pkl","rb"))["good frames"];Z=np.array([p for q in r for p in q[1]]);show("good frames, flat list",Z)
for k in("known","new","two"):show("  "+k,Z[np.isin(Z[:,0],[i for i,q in enumerate(kd) if q==k])])
# steady part per piece (same offset in every opening = line drawn beside its lash) against the part that changes
ep=np.cumsum(np.r_[0,np.diff(good)>60]);e=dict(zip(good,ep));W=np.array([(e[q[0]],*p) for q in r for p in q[1]]);W=W[(W[:,4]>40)];sd=[];ch=[]
for k in {(a,b) for a,b in W[:,1:3]}:
    w=W[(W[:,1]==k[0])&(W[:,2]==k[1])];h=w[:,0]%2==0
    if h.sum()>20 and (~h).sum()>20:m=np.median(w[h,3]);sd.append(abs(m));ch+=[(abs(v),abs(v-m)) for v in w[~h,3]]
ch=np.array(ch);print("  steady offset per piece (half 1): median %.2f px, over 2 px in %.2f of pieces | half 2: distance %.2f px as is, %.2f after taking the steady part off"%(np.median(sd),(np.array(sd)>2).mean(),*np.median(ch,0)))
