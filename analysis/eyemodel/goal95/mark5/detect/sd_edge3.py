# FLAG version: which edge rays lie in shadow (light just outside the edge below a limit), and is what is left clean?  (from sd_edge2)
# does dividing out the measured shadow bring the pupil edge back? Shadow on a 50-degree sector of the lower edge; pupil circle and lit iris are found again FROM THE SHADOWED frame (nothing known in advance). The light is read on the iris only, from 2 quarter px outside the edge, and carried inwards.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from sd_edge import *
import sd_iris2 as I2
_e=I2.edge;_c={}
def ce(g,c):
    k=(g.tobytes()[:0],float(c[0]),float(c[1]));k=(float(g[::9,::9].sum()),)+k[1:]
    if k not in _c:_c[k]=_e(g,c)
    return _c[k]
I2.edge=ce
R={};F_=[]
for f in(42620,42622,42624,42626):
    g=np.asarray(Q[f]).astype(np.float32);t=edge(g,P[f]/4);an=np.radians(np.arange(35,146,3));V=rays(g,t,an);lo=np.median(V[:,n<-7]);fx=lo+.5*(np.median(V[:,(n>3)&(n<6)])-lo);b=methods(V,fx);r=np.hypot(XX-t[0],YY-t[1]);th=np.arctan2(YY-t[1],XX-t[0]);L0,_=lit(f,t,OP[f])
    for mid in(60,90,120):
        for a in(0.,.1,.2,.4,.6):
            for off in((0,2,4) if a else (0,)):
                w=1/(1+np.exp((np.abs(th-np.radians(mid))-np.radians(25))/np.radians(2)));h=np.round(g*(1-a*w/(1+np.exp((r-t[2]-off)/.8))));t2=edge(h,(t[0],t[1]))
                if not t2:R.setdefault((a,off,"lost"),[]).append(1);continue
                L=lit(f,t2,OP[f],m=100)[0]
                if L is None:R.setdefault((a,off,"lost"),[]).append(1);continue
                r2=np.hypot(XX-t2[0],YY-t2[1]);k=((r2>t2[2]+2)&(r2<95)&(h<120)&(L<120)).astype(np.float32);B=lambda z:cv2.GaussianBlur(z*k,(0,0),1.2);q=B(h)/np.maximum(B(L),1e-3);ok=(cv2.GaussianBlur(k,(0,0),1.2)>.25);q[~ok]=np.nan;q/=np.nanmedian(q[(YY>t2[1]+20)&(r2>t2[2]+12)])
                ri=np.arange(2,7,.5);qr=mc(np.nan_to_num(q,nan=1.),[t2[1]+np.sin(an)[:,None]*(t2[2]+ri),t2[0]+np.cos(an)[:,None]*(t2[2]+ri)],order=1).min(1);m=methods(rays(h,t,an),fx)
                for x_,y_,z_ in zip(qr,np.abs((m-b)[:,1]),np.abs((m-b)[:,2])):F_.append((f,a,off,x_,y_,z_))
F_=np.array(F_)
for lim in(.97,.95,.92,.88):
    fl=F_[:,3]<lim;cl=F_[:,1]==0;print("limit %.2f: clean frames, rays flagged %.0f %%"%(lim,100*fl[cl].mean()),end="");S=~cl&(F_[:,1]<.5)
    for c,nm in((4,"steepest"),(5,"half level")):
        bad=F_[:,c]>1;print(" | %s: rays off > 1 px caught %.0f %%, mean error %.2f -> %.2f px after leaving flagged out"%(nm,100*fl[S&bad].mean(),np.nanmean(F_[S,c]),np.nanmean(F_[S&~fl,c])),end="")
    print()
for a in(.1,.2,.4):
    for off in(0,2,4):k=(F_[:,1]==a)&(F_[:,2]==off)&(F_[:,5]>1);print("%d %% reach %2d px: half-level rays off > 1 px: %d, caught at .95: %.0f %%"%(100*a,off*4,k.sum(),100*(F_[k,3]<.95).mean() if k.any() else np.nan))
