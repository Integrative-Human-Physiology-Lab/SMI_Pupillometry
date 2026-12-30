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
R={}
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
                rr=np.clip(r2,t2[2]+2.5,None);qq=mc(np.nan_to_num(q,nan=1.),[t2[1]+(YY-t2[1])/np.maximum(r2,1)*rr,t2[0]+(XX-t2[0])/np.maximum(r2,1)*rr],order=1,mode="nearest");x=lo+(h-lo)/np.clip(qq,.25,1.25)
                s=np.abs(an-np.radians(mid))<np.radians(20);m=methods(rays(h,t,an),fx);c=methods(rays(x.astype(np.float32),t,an),fx)
                for i,nm in enumerate(("fixed","steepest","half")):
                    R.setdefault((a,off,nm),[]).append(np.nanmedian((m-b)[s,i]));R.setdefault((a,off,nm+"+corr"),[]).append(np.nanmedian((c-b)[s,i]))
print("mean |shift| over frames and places, full px: raw -> after dividing out the measured shadow");print("dark reach | fixed          steepest       half level     | n")
for a,off in [(0.,0)]+[(a,o) for a in(.1,.2,.4,.6) for o in(0,2,4)]:
    j=lambda k:np.mean(np.abs(R.get((a,off,k),[np.nan])));print("%3d %%  %2d   | %5.2f -> %5.2f | %5.2f -> %5.2f | %5.2f -> %5.2f | %d lost %d"%(100*a,off*4,j("fixed"),j("fixed+corr"),j("steepest"),j("steepest+corr"),j("half"),j("half+corr"),len(R.get((a,off,"fixed"),[])),len(R.get((a,off,"lost"),[]))))
