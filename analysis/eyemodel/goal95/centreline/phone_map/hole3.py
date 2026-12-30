import io,contextlib
src=open("hole2.py").read().split("sh=lambda")[0];exec(src)
def brute(L,hole,patch,n=26,hm=10.):
    u=(hole[:,1]-hole[:,1].min())/np.ptp(hole[:,1]);h=np.linspace(.1,hm,n);X=np.stack([lift(hole,np.full(6,v)) for v in np.linspace(.1,hm,100)]);hv=np.linspace(.1,hm,100);a,b=np.meshgrid(h,h,indexing="ij");hh=a[...,None]+(b-a)[...,None]*u
    Y=np.stack([np.stack([np.interp(hh[...,i],hv,X[:,i,c]) for c in range(3)],-1) for i in range(6)],-2);S=Y.shape[:2];c=cast(L,Y.reshape(-1,3)).reshape(*S,6,2);e=np.sqrt(np.nan_to_num(((c-patch)**2).sum(-1),nan=1e5).mean(-1));k=np.unravel_index(e.argmin(),S);return e[k],a[k].round(1),b[k].round(1),c[k]
# sanity: cast a known hole with a known light, recover it
L=LT["LED_N_near"];u=(H2[:,1]-H2[:,1].min())/np.ptp(H2[:,1]);t=cast(L,lift(H2,3+3*u));print("self-test: truth 3,6 ->",[x.round(1) if i else round(float(x),2) for i,x in enumerate(brute(L,H2,t)[:3])]);print("px shift per mm height, by light:",{l:((cast(L,lift(H2.mean(0)[None],[2.]))-H2.mean(0))/2).round(0).tolist() for l,L in LT.items()})
print("needed shift: top",(P[[0,5]].mean(0)-H2[[0,5]].mean(0)).round(),"tip",(P[2]-H2[2]).round())
for l,L in LT.items():q=brute(L,H2,P);print(l,"err %.1f"%q[0],"height top/tip",q[1],q[2],"predicted",q[3].round().tolist())
g=[]
for a in range(-90,91,5):
    for e in range(-40,86,5):q=brute(dirv(a,e),H2,P,16);g.append((round(float(q[0]),1),a,e,float(q[1]),float(q[2])))
g.sort();print("any light:",g[:8]);print("target",P.round().tolist())
