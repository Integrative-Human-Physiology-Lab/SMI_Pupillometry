# two shared numbers together (height gain + sideways / depth / up-down of the eye), chosen on the other lashes; does the second one add anything on the lash left out?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/shared_motion.py").read().split("base={k")[0])
import gpu_means as GM
g1=np.arange(-.2,.61,.1);J={"x":np.arange(-1.2,1.21,.3),"y":np.arange(-1.2,1.21,.3),"depth":np.arange(-3,3.01,.75)};PF0=PF.clone()
def two(k,a,m,b):   # eye moved by b on axis m, lash tips a mm per 100 px
    global PF
    e=np.full((len(HT),8),np.nan)
    for i in use:
        p=L.P[k][i]
        if p is None:continue
        d=torch.zeros(3,device=dv);d["x y depth".split().index(m)]=b*z[i];GM.C=C0+d;s=cast(lift(T(p)[None].expand(len(HT),24,2),PF0+a*z[i]*u[None]),LP["near"]);GM.C=C0;o,mm,v=dist(s,i);w=(v&(mm>.3)).float();c=v.float().sum(1);ee=((o.abs()*w)+7.*(v.float()-w)).sum(1)/c.clamp(min=1);e[:,i]=torch.where(c>=5,ee,torch.full_like(ee,float("nan"))).cpu().numpy()
    return held(e)[0]
for m,gb in J.items():
    H=np.array([[[two(k,a,m,b) for b in gb] for a in g1] for k in KS]);o=[];pk=[];o1=[];z0=int(np.argmin(abs(gb)))
    for q in range(len(KS)):
        t=np.nanmean(np.delete(H,q,0),0);a,b=np.unravel_index(np.nanargmin(t),t.shape);o.append(H[q,a,b]);pk.append((round(float(g1[a]),1),round(float(gb[b]),2)));o1.append(H[q,int(np.nanargmin(t[:,z0])),z0])
    print("%-5s height gain alone %.2f px, with %s %.2f px on left-out lashes |"%(m,np.mean(o1),m,np.mean(o)),np.round(o,2),pk,flush=True)
