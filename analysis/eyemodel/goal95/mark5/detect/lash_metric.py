# metric step (Tomasi-Kanade 1992 sec 3.4, scaled orthography): the 2x3 camera of every frame must be scale x two perpendicular unit rows. finds the one 3x3 that does it -> depth in px/mm, turn in degrees. checked on a planted fan first
import sys
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_modes2.py").read().split("ue=np.unique(ep)")[0].replace("print(","(lambda *a,**k:None)("))
from scipy.optimize import least_squares
def cams(ix,z,s):
    Zp=np.einsum("hpk,hk->hp",BZ,z);X=np.concatenate([XA[ix],N[ix]*Zp[None,...,None]],-1);y=O[ix]-np.einsum("hpk,hk->hp",BZ,s);q=lstw(X.reshape(len(ix),-1,8),y.reshape(len(ix),-1),np.diag([.3]*6+[.05]*2));A0=np.array([OUT[H[i]]["C"] for i in ix]);J=np.zeros((len(ix),2,3));J[:,:,:2]=A0[:,:2].transpose(0,2,1);J[:,0,0]+=q[:,2]/100;J[:,0,1]+=q[:,3]/100;J[:,1,0]+=q[:,4]/100;J[:,1,1]+=q[:,5]/100;J[:,:,2]=q[:,6:];return J
def metric(J):   # Q lower part: x,y kept, new depth = c*z + a*x + b*y ; plus frame of reference rotation
    def mats(p):Q=np.eye(3);Q[0,2],Q[1,2],Q[2,2]=p[3],p[4],np.exp(p[2]);Q[0,0],Q[1,1],Q[0,1]=np.exp(p[0]),np.exp(-p[0]),p[1];return J@Q
    def res(p):M=mats(p);a=(M[:,0]**2).sum(1);b=(M[:,1]**2).sum(1);c=(M[:,0]*M[:,1]).sum(1);k=(a+b)/2;return np.r_[(a-b)/k,2*c/k,.02*p]
    best=None
    for c0 in(-4,-3,-2,-1,0):
        for t in(-.5,0,.5):
            for u_ in(-.5,0,.5):q=least_squares(res,[0,0,c0,t,u_],loss="soft_l1",f_scale=.03);best=q if best is None or q.cost<best.cost else best
    M=mats(best.x);k=np.sqrt(((M**2).sum((1,2)))/2);u_,_,v=np.linalg.svd(M,full_matrices=False);R2=u_@v;R3=np.concatenate([R2,np.cross(R2[:,0],R2[:,1])[:,None]],1);return best,k,R3,res(best.x)[:2*len(J)]
def angles(R3):   # turn against the middle pose
    u_,_,v=np.linalg.svd(R3.mean(0));Rm=u_@v;D=R3@Rm.T;return np.degrees(np.c_[D[:,2,1]-D[:,1,2],D[:,0,2]-D[:,2,0],D[:,1,0]-D[:,0,1]]/2)
def report(ix,nm,truth=None):
    global O;b=rigid(ix,True,it=40);J=cams(ix,b[1],b[2]);q,k,R3,rs=metric(J);an=angles(R3);Zp=np.einsum("hpk,hk->hp",BZ,b[1])
    sl=[np.polyfit(l[ix],an[:,i],1)[0]*100 for i in range(3)];cr=[np.corrcoef(l[ix],an[:,i])[0,1] for i in range(3)];dz=np.exp(-q.x[2])*Zp
    print(nm,"| breaks the rotation rule by %.3f (no depth: %.3f) | turn up-down %.1f deg SD, %.2f deg per 100 px lid (r %.2f); left-right SD %.1f, %.2f (r %.2f); in picture SD %.1f | size change SD %.1f %% | depth spread %.0f px = %.2f mm"%(np.abs(rs).mean(),np.abs(np.r_[((J[:,0,:2]**2).sum(1)-(J[:,1,:2]**2).sum(1)),2*(J[:,0,:2]*J[:,1,:2]).sum(1)]).mean(),an[:,0].std(),sl[0],cr[0],an[:,1].std(),sl[1],cr[1],an[:,2].std(),100*(k/k.mean()).std(),dz.std(),dz.std()/57.4),"" if truth is None else "| TRUE depth spread %.0f px, r %.2f"%(truth.std(),abs(np.corrcoef(truth.ravel()-np.c_[Q.reshape(-1,2),np.ones(L*6)]@np.linalg.lstsq(np.c_[Q.reshape(-1,2),np.ones(L*6)],truth.ravel(),rcond=None)[0],Zp.ravel()-np.c_[Q.reshape(-1,2),np.ones(L*6)]@np.linalg.lstsq(np.c_[Q.reshape(-1,2),np.ones(L*6)],Zp.ravel(),rcond=None)[0])[0,1])),flush=True);return b,q,k,R3,an,dz
if __name__=="__main__":
    Or=O.copy()
    for sd in range(4):
        r=np.random.default_rng(sd);zt=np.einsum("hpk,hk->hp",BZ,np.c_[r.normal(0,60,L),r.normal(0,40,L),r.normal(0,8,L)])+120*Q[...,1]*.6;thx=np.radians(4.7)*(l-LM)/100+np.radians(r.normal(0,.5,len(H)));thy=np.radians(r.normal(0,1.5,len(H)));k=1+r.normal(0,.01,len(H));A0=np.array([OUT[h]["C"] for h in H]);y=np.zeros_like(O)
        P3=np.concatenate([(PM-C0),zt[...,None]],-1);base=np.einsum("hpj,tjk->thpk",(PM-C0),A0[:,:2])
        for t in range(len(H)):
            cx,sx,cy,sy=np.cos(thx[t]),np.sin(thx[t]),np.cos(thy[t]),np.sin(thy[t]);R=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]);X=(P3@R.T)[...,:2]*k[t];y[t]=((X-base[t])*N[t]).sum(-1)
        O=y+np.repeat(r.normal(0,.5,(len(H),L,1)),6,2)+r.normal(0,.4,(len(H),L,1))*U;report(np.arange(len(H)),"PLANT %d (4.7 deg per 100 px; noise as real)"%sd,zt)
    O=Or;x=report(np.arange(len(H)),"REAL all");e2=np.random.default_rng(5).permutation(len(np.unique(ep)));h1=np.isin(ep,np.unique(ep)[e2[::2]]);a=report(np.nonzero(h1)[0],"REAL half 1");b=report(np.nonzero(~h1)[0],"REAL half 2")
    W=np.c_[Q.reshape(-1,2),np.ones(L*6)];de=lambda v:v.ravel()-W@np.linalg.lstsq(W,v.ravel(),rcond=None)[0];print("depths of the two halves (tilt taken out): r %.2f"%np.corrcoef(de(a[5]),de(b[5]))[0,1]);pickle.dump(dict(b=x[0],k=x[2],R=x[3],an=x[4],dz=x[5],H=H,l=l),open("detect/lash_metric.pkl","wb"))
