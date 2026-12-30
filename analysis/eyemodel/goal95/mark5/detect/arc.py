# seven lashes as real hairs: planar arc with one smooth bend (curvature grows linearly along it): root(3) direction(2) bend plane(1) length k0 k1. One lid motion per frame.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/seven.py").read().split("def go(")[0];exec(src)
N=40;u=np.linspace(0,1,N)
def hair(q):          # q: root px(2)/50, height, az, el, roll, length mm, k0, k1  (total bend angles in rad)
    X0,_=lift(q[None,:2]*50,np.array([q[2]]));t=np.array([np.cos(q[4])*np.sin(q[3]),np.sin(q[4]),-np.cos(q[4])*np.cos(q[3])]);a=np.cross(t,[0,1.,0]);a/=np.linalg.norm(a)+1e-9;b=np.cross(t,a);nn=np.cos(q[5])*a+np.sin(q[5])*b
    th=q[7]*u+q[8]*u*u/2;d=np.cos(th)[:,None]*t+np.sin(th)[:,None]*nn;d=(d[1:]+d[:-1])/2;return X0+np.vstack([np.zeros(3),np.cumsum(d,0)])*q[6]/(N-1)
F0=[5,8,11,13,15,17,40];ob0={k:v for k,v in base.items() if k[0] in F0}
def fit(to=K7,hide=None,seeds=6,frames=F0):
    ob={k:v for k,v in ob0.items() if k[0] in frames}
    if to:ob.update({(40,a):rs(np.array(D40[b]),40) for a,b in zip(N7,to)})
    HID=ob.pop(hide,None);F=[f for f in frames if f!=40 or to];mv=[f for f in F if f!=11];nq=63;J0=json.load(open("detect/open3d.json"))["M"];mo=lambda z,f:np.zeros(6) if f==11 else z[nq+6*mv.index(f):nq+6*mv.index(f)+6]
    def fun(z):
        o=[]
        for i,a in enumerate(N7):
            q=z[9*i:9*i+9];X=hair(q);h=np.linalg.norm(X-T,axis=1)-12;o+=[6*np.minimum(h,0)[::3],[1.*(q[2]-1.2),.8*max(0,abs(q[7]+q[8]/2)-1.3)*5,2*min(0,q[7])*5,2*min(0,q[7]+q[8])*5,1.5*max(0,q[6]-9),1.5*min(0,q[6]-2)]]
            if i:p=z[9*i-9:9*i];o.append(.6*np.array([q[2]-p[2],2*(q[6]-p[6])/3,2*(q[7]+q[8]/2-p[7]-p[8]/2)]))      # neighbours alike, weak
            for f in F:
                if (f,a) not in ob:continue
                p=place(X,mo(z,f));o.append(d2c(ob[f,a][::3],p).ravel())
                if a=="66" and f==15:o.append(p[-1]-ob[f,a][-1])
                if f==11:o+=[.3*(p[0]-ob[f,a][0]),.3*(p[-1]-ob[f,a][-1])]
        for f in mv:o.append(4*mo(z,f)[3:])
        return np.concatenate([np.ravel(x) for x in o])
    R=[]
    for sd in range(seeds):
        g=np.random.default_rng(sd);z=[]
        for a in N7:
            P=ob0[11,a];h0=g.uniform(.5,1.8);h1=g.uniform(1.5,4.5);A,_=lift(P[[0,-1]],np.array([h0,h1]));d=A[1]-A[0];L=np.linalg.norm(d);d/=L;z+=[*(P[0]/50),h0,np.arctan2(d[0],-d[2]),np.arcsin(np.clip(d[1],-1,1)),g.uniform(-3.1,3.1),max(L,2.5),.4,.2]
        s=LS(fun,np.r_[z,np.concatenate([np.array(J0[str(f)]) if f!=40 else np.r_[-.15,0,0,0,0,0] for f in mv])],loss="soft_l1",f_scale=3,max_nfev=120,x_scale="jac");R.append((s.cost,s.x))
    R.sort(key=lambda t:t[0]);z=R[0][1];X={a:hair(z[9*i:9*i+9]) for i,a in enumerate(N7)};e={f:round(float(np.mean([np.hypot(*d2c(ob[f,a],place(X[a],mo(z,f))).T).mean() for a in N7 if (f,a) in ob])),2) for f in F}
    alt=[({a:hair(t[1][9*i:9*i+9]) for i,a in enumerate(N7)},{f:mo(t[1],f) for f in F},t[0]) for t in R]
    hid=None if HID is None else float(np.hypot(*d2c(HID,place(X[hide[1]],mo(z,hide[0]))).T).mean());return X,{f:mo(z,f) for f in F},e,[round(t[0]) for t in R],alt,hid
if __name__=="__main__":
    import pickle,time
    H=lambda X:{a:(np.linalg.norm(x-T,axis=1)-12)[[0,20,39]].round(1).tolist() for a,x in X.items()}
    t=time.time();X,M,e,c,alt,_=fit();print("arcs: px per frame",e,"costs over starts",c,"(%.0f s)"%(time.time()-t));print(" heights root/mid/tip",H(X));print(" next best start",H(alt[1][0]));print(" slides",{f:round(float(np.linalg.norm(m[3:])),1) for f,m in M.items()},"turn",{f:round(float(np.degrees(np.linalg.norm(m[:3]))),1) for f,m in M.items()},flush=True)
    pickle.dump(alt,open("detect/arc.pkl","wb"))
