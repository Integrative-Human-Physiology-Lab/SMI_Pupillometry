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
def go(names,to,hide=None):
    ob={k:v_ for k,v_ in base.items() if k[1] in names}
    if to:ob.update({(40,a):rs(np.array(D40[b]),40) for a,b in zip(names,to)})
    HID=ob.pop((40,hide),None)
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
    if HID is not None:
        i=names.index(hide);e['hid']=float(np.hypot(*d2c(HID,place(BZ@z[15*i:15*i+15].reshape(5,3),mo(z,40))).T).mean())
    return b.cost,e,(np.linalg.norm(mo(z,40)[3:]) if to else 0)

def flat(names,to,h):
    A_=[(base[11,a],rs(np.array(D40[b]),40)) for a,b in zip(names,to) if a!=h];c=np.vstack([p for p,_ in A_]).mean(0);d=np.vstack([q for _,q in A_]).mean(0)-c
    mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T
    r=LS(lambda m:np.concatenate([d2c(q[::3],mv(m,p)).ravel() for p,q in A_]),np.r_[d/10,0,0,0,0],loss="soft_l1",f_scale=3)
    return float(np.hypot(*d2c(rs(np.array(D40[to[names.index(h)]]),40),mv(r.x,base[11,h])).T).mean())
for l,n,to in(("right, 7",N7,K7),("reversed, 7",N7,K7[::-1]),("64..71 right",N7[:6],K7[:6]),("64..71 shifted",N7[:6],K7[1:]),("65..72 right",N7[1:],K7[1:]),("65..72 shifted",N7[1:],K7[:6])):
    a=[go(n,to,h)[1]["hid"] for h in n];b=[flat(n,to,h) for h in n]
    print("%-16s hidden lash in 40: 3D median %.1f mean %.1f %s | flat median %.1f mean %.1f %s"%(l,np.median(a),np.mean(a),np.round(a,1).tolist(),np.median(b),np.mean(b),np.round(b,1).tolist()),flush=True)
