# all seven lashes, stiff 3D curves, one lid motion per frame, frames 5,8,11 (7 lashes), 13,15,17 (66,71,72), 40 (7). Does the right order in 40 beat wrong orders?
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import open3d as M
    from open3d import *
D40=json.load(open("detect/f40.json"));N7=["64","65","66","67","68","71","72"];K7=["80","81","82","83","84","85","86"];F0=[5,8,11,13,15,17,40]
base={(f,a):M.O[f,a] for f in F0 if f!=40 for a in("66","71","72")}
for f in(5,8,11):
    for a in("64","65","67","68"):base[f,a]=rs(np.array(C3[str(42608+f)][a]) if "C3" in globals() else np.array(json.load(open("detect/f3c.json"))[str(42608+f)][a]),40)
def go(names,to):
    ob={k:v_ for k,v_ in base.items() if k[1] in names}
    if to:ob.update({(40,a):rs(np.array(D40[b]),40) for a,b in zip(names,to)})
    F=[f for f in F0 if f!=40 or to];mv_=[f for f in F if f!=11];nC=15*len(names);C0=np.concatenate([lam(ob[11,a],1.5,3.).ravel() for a in names]);J0=json.load(open("detect/open3d.json"))["M"]
    mo=lambda z,f:np.zeros(6) if f==11 else z[nC+6*mv_.index(f):nC+6*mv_.index(f)+6]
    def fun(z):
        o=[]
        for i,a in enumerate(names):
            C=z[15*i:15*i+15].reshape(5,3);X=BZ@C;o+=[np.diff(C,2,axis=0).ravel(),4*np.minimum(np.linalg.norm(X-T,axis=1)-12,0)[::3]]
            for f in F:
                if (f,a) not in ob:continue
                p=place(X,mo(z,f));o.append(d2c(ob[f,a][::3],p).ravel())
                if a=="66" and f==15:o.append(p[-1]-ob[f,a][-1])
                if f==11:o+=[.3*(p[0]-ob[f,a][0]),.3*(p[-1]-ob[f,a][-1])]
        for f in mv_:o.append(4*mo(z,f)[3:])
        return np.concatenate(o)
    b=None
    for t in(((-.15,.0),) if to else ((0,),)):
        s=LS(fun,np.r_[C0,np.concatenate([np.array(J0[str(f)]) if f!=40 else np.r_[t[0],0,0,0,0,0] for f in mv_])],loss="soft_l1",f_scale=3,max_nfev=35);b=s
    z=b.x;e={(f,a):float(np.hypot(*d2c(ob[f,a],place(BZ@z[15*i:15*i+15].reshape(5,3),mo(z,f))).T).mean()) for i,a in enumerate(names) for f in F if (f,a) in ob}
    return b.cost,e,(np.linalg.norm(mo(z,40)[3:]) if to else 0)
import time
def show(l,names,to):
    t=time.time();c,e,s=go(names,to);print("%-34s cost %.0f | in 40 %.2f px | other frames %.2f px | slide in 40 %.1f mm (%.0f s)"%(l,c,np.mean([v_ for (f,a),v_ in e.items() if f==40]),np.mean([v_ for (f,a),v_ in e.items() if f!=40]),s,time.time()-t),flush=True);return e
e=show("7 lashes, right order",N7,K7);print("   in 40:",{a:round(e[40,a],1) for a in N7})
show("64..71 right",N7[:6],K7[:6]);show("64..71 shifted by one (->81..86)",N7[:6],K7[1:])
show("65..72 right",N7[1:],K7[1:]);show("65..72 shifted by one (->80..85)",N7[1:],K7[:6])
w=K7[:];w[3],w[4]=w[4],w[3];show("67 and 68 swapped",N7,w);w=K7[:];w[1],w[2]=w[2],w[1];show("65 and 66 swapped",N7,w);show("reversed",N7,K7[::-1])
