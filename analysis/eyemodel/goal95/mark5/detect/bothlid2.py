# one lid motion for both sides: the 3 right lines (as open3d) + 9 points of the left lash patch moved by its measured registration, each with a free height
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import leftlid as LL
    from leftlid import *
FM_=[f for f in FF if f!=11];gx,gy=np.meshgrid([310,350,390],[440,470,500]);P0=np.c_[gx.ravel(),gy.ravel()].astype(float);tr={}
for f in FM_:
    r,c=reg(11,f,L_,f>=13);m=r[0].x;tr[f]=(P0-c)@(np.eye(2)+m[2:].reshape(2,2)).T+c+m[:2];print("left patch 11 ->",f,"match %.2f"%-r[0].fun,flush=True)
old=dict(tr)
N13={f:N_[f] for f in(13,14,15,16,17)};c13=old[13].mean(0)
def reg13(f):
    x0,y0=(c13-[60,45]).astype(int);yy,xx=np.mgrid[y0:y0+90:4,x0:x0+120:4];q=np.c_[xx.ravel(),yy.ravel()].astype(float);v=mc(N_[13],q.T[::-1],order=1)
    def g(m):
        w=mc(N_[f],((q-c13)@(np.eye(2)+np.reshape(m[2:],(2,2))).T+c13+m[:2]).T[::-1],order=1,mode="constant");return -(np.corrcoef(v,w)[0,1] if w.std()>1e-3 else 0)
    r=[DE(g,[(-15,15),(-60,10)]+[(-.15,.15)]*4,seed=k,maxiter=150,popsize=15) for k in range(3)];r.sort(key=lambda t:t.fun);return r
for f in(14,15,16,17):
    r=reg13(f);m=r[0].x;tr[f]=(old[13]-c13)@(np.eye(2)+m[2:].reshape(2,2)).T+c13+m[:2];print("from 13 ->",f,"match %.2f"%-r[0].fun,"move",m[:2].round(1).tolist(),"starts agree",[t.x[:2].round(0).tolist() for t in r[1:]],"differs from the old track by %.1f px"%np.hypot(*(tr[f]-old[f]).T).mean(),flush=True)
A3=["66","71","72"];X0={a:np.array(J["X"][a]) for a in A3};C0=np.concatenate([np.linalg.lstsq(BZ,X0[a],rcond=None)[0].ravel() for a in A3]);n=len(FM_)
def run(left,hmin=0.,hide=()):
    def fun(z):
        o=[];Mo=lambda f:np.zeros(6) if f==11 else z[54+6*FM_.index(f):60+6*FM_.index(f)]
        h=hmin+np.abs(z[45:54]);XL,_=lift(P0,h)
        for i,a in enumerate(A3):
            C=z[15*i:15*i+15].reshape(5,3);X=BZ@C;o+=[np.diff(C,2,axis=0).ravel(),4*np.minimum(np.linalg.norm(X-T,axis=1)-12,0)]
            for f in FF:
                p=place(X,Mo(f));o.append(d2c(O[f,a][::2],p).ravel())
                if a=="66" and f in(14,15,16):o.append(p[-1]-O[f,a][-1])
                if a!="66" and f==11:o+=[.3*(p[0]-O[f,a][0]),.3*(p[-1]-O[f,a][-1])]
        for f in FM_:
            if left and f not in hide:o.append((place(XL,Mo(f))-tr[f]).ravel())
            o.append(4*Mo(f)[3:])
        o.append(.2*(h-2));return np.concatenate(o)
    s=LS(fun,np.r_[C0,np.full(9,1.5),np.concatenate([np.r_[J["M"][str(f)]] for f in FM_])],loss="soft_l1",f_scale=3,max_nfev=60);z=s.x;Mo=lambda f:np.zeros(6) if f==11 else z[54+6*FM_.index(f):60+6*FM_.index(f)];h=hmin+np.abs(z[45:54]);XL,_=lift(P0,h)
    return {f:float(np.hypot(*(place(XL,Mo(f))-tr[f]).T).mean()) for f in FM_}

def flat(f,g):   # 6-number flat move g -> f from the right lines only, applied to the left points
    c=O[g,"66"].mean(0);mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T
    r=LS(lambda m:np.concatenate([d2c(O[f,a][::2],mv(m,O[g,a])).ravel() for a in A3]+[.05*m[2:]]),np.r_[(O[f,"66"].mean(0)-c)/10,0,0,0,0],loss="soft_l1",f_scale=3);q=P0 if g==11 else tr[g];return float(np.hypot(*(mv(r.x,q)-tr[f]).T).mean())
nb={8:(9,),9:(8,10),10:(9,11),13:(11,14),14:(13,15),15:(14,16),16:(15,17),17:(16,)}
R=[]
for f in FM_:
    a=run(True,0.,(f,))[f];b=[flat(f,g) for g in nb[f]];stay=[float(np.hypot(*((P0 if g==11 else tr[g])-tr[f]).T).mean()) for g in nb[f]];R.append((a,min(b),min(stay)));print("frame",f,"left hidden: one 3D lid %.1f px | flat move, better neighbour %.1f | no move %.1f"%R[-1],flush=True)
print("median",np.median(R,0).round(1));e=run(True,0.,(13,14,15,16,17));print("left hidden in ALL of 13-17:",{f:round(e[f],1) for f in(13,14,15,16,17)});e=run(True,0.,(14,15,16,17));print("left seen in 13 only, hidden 14-17:",{f:round(e[f],1) for f in(14,15,16,17)})
