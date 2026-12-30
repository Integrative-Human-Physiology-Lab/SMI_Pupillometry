# one lid motion for both sides: the 3 right lines (as open3d) + 9 points of the left lash patch moved by its measured registration, each with a free height
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import leftlid as LL
    from leftlid import *
FM_=[f for f in FF if f!=11];gx,gy=np.meshgrid([310,350,390],[440,470,500]);P0=np.c_[gx.ravel(),gy.ravel()].astype(float);tr={}
for f in FM_:
    r,c=reg(11,f,L_,f>=13);m=r[0].x;tr[f]=(P0-c)@(np.eye(2)+m[2:].reshape(2,2)).T+c+m[:2];print("left patch 11 ->",f,"match %.2f"%-r[0].fun,flush=True)
A3=["66","71","72"];X0={a:np.array(J["X"][a]) for a in A3};C0=np.concatenate([np.linalg.lstsq(BZ,X0[a],rcond=None)[0].ravel() for a in A3]);n=len(FM_)
def run(left,hmin=0.):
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
            if left:o.append((place(XL,Mo(f))-tr[f]).ravel())
            o.append(4*Mo(f)[3:])
        o.append(.2*(h-2));return np.concatenate(o)
    s=LS(fun,np.r_[C0,np.full(9,1.5),np.concatenate([np.r_[J["M"][str(f)]] for f in FM_])],loss="soft_l1",f_scale=3,max_nfev=60);z=s.x;Mo=lambda f:np.zeros(6) if f==11 else z[54+6*FM_.index(f):60+6*FM_.index(f)];h=hmin+np.abs(z[45:54]);XL,_=lift(P0,h)
    print("\nwith left" if left else "\nright only","hmin",hmin,"cost %.0f"%s.cost,"| right lines px",{a:round(float(np.mean([np.hypot(*d2c(O[f,a],place(BZ@z[15*i:15*i+15].reshape(5,3),Mo(f))).T).mean() for f in FF])),2) for i,a in enumerate(A3)},"| left points px",{f:round(float(np.hypot(*(place(XL,Mo(f))-tr[f]).T).mean()),1) for f in FM_},"| left heights mm",h.round(1).tolist(),"\n turn",{f:round(float(np.degrees(np.linalg.norm(Mo(f)[:3]))),1) for f in FM_},"slide",{f:round(float(np.linalg.norm(Mo(f)[3:])),1) for f in FM_},"right tips mm",[(np.linalg.norm(BZ@z[15*i:15*i+15].reshape(5,3)-T,axis=1)-12)[[0,25,49]].round(1).tolist() for i in range(3)],flush=True)
    return {f:Mo(f).tolist() for f in FF},s.cost
if __name__=="__main__":
    run(False);M1,_=run(True);M2,_=run(True,1.);json.dump(dict(M1=M1,M2=M2),open("detect/bothlid.json","w"))
