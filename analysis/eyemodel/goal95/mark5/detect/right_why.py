import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from kt5 import *
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from kt5_3d import lift
T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"));f=42708;C=np.array(GE["T"][4],float);E=dict(h0=0,h1=2.6,hm=-2,up=-5)
q=np.vstack([T5[str(f)]["19"],X[str(f)]["19"]]);m=29;s=np.arange(len(q))/m;h=np.maximum(0,E["h0"]+(E["h1"]-E["h0"])*s+4*s*(1-s)*E["hm"]);print("height along the lash, every 4th point:",h[::4].round(1));c=cast(q,h,E["up"],"near");print("shadow points crop:",(c-[900,0])[::4].round().tolist())
for lamp in GE["L"]:
    l=np.array(GE["L"][lamp],float)+[0,-5 if lamp=="near" else 0,0];P=lift(q,np.zeros(len(q)));n=(P-C)/12;v=l-P;v/=np.linalg.norm(v,axis=1)[:,None];print(lamp,"light angle to the eye surface under the right lash, deg (90 = no light):",np.degrees(np.arccos((n*v).sum(1)))[::6].round())
for n_ in("18","?","19"):
    for h1 in(1.5,2.5,3.5,5):
        q_=np.array(T5[str(f)][n_]);q_=np.vstack([q_,X[str(f)][n_]]) if n_ in X[str(f)] else q_;t=np.linspace(0,1,len(q_));c=cast(q_,1.36+(h1-1.36)*t,-1,"near");d=np.hypot(*np.diff(c,axis=0).T);print(n_,"root 1.36 tip",h1,"shadow",(c[0]-[900,0]).round(),(c[-1]-[900,0]).round(),"missing points",int((~np.isfinite(c).all(1)).sum()),"biggest step px %.0f"%np.nanmax(d))
