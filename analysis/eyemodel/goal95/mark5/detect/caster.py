# which lash can cast each shadow band? heights (top, bottom) and lamp height are fitted on the slow frames, then must predict the fast frames
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from together import *
g=json.load(open("geom.json"));A_=lambda k:np.array(g[k],float);pos,fwd,rt,up_=map(A_,("pos","fwd","rt","up"));Fc,Wd,Hd,Rr=g["F"],g["W"],g["H"],g["R"];T_=np.array(g["T"][4])
nrm=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
def hit(o,d,r):c=o-T_;B=(c*d).sum(-1);q=B*B-(c*c).sum(-1)+r*r;return np.where(q>0,-B-np.sqrt(np.maximum(q,0)),np.nan)
def cast(P,a,b,up,lamp):
    P=np.asarray(P,float);P=P if P[0,1]<=P[-1,1] else P[::-1];l=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];e=a+(b-a)*l/l[-1];L=np.array(g["L"][lamp])+[0,up,0];sx=Wd-1-(P[:,0]+900-235);sy=Hd-P[:,1]
    d=nrm(fwd+rt*((sx-Wd/2)/Fc)[:,None]+up_*((sy-Hd/2)/Fc)[:,None]);X=pos+d*hit(pos,d,Rr+e)[:,None];r=nrm(X-L);Y=L+r*hit(L,r,Rr)[:,None];c=Y-pos;z=c@fwd;return np.c_[Wd-1-(Wd/2+Fc*(c@rt)/z)+235-900,Hd-(Hd/2+Fc*(c@up_)/z)]
M=json.load(open("detect/mass5.json"));G0=np.concatenate(M["42716"]["cs"]);BD={}
for n,P in B.items():
    P=rs(P,9)
    for f,o in M.items():
        if o["lost"]:continue
        Q=np.concatenate(o["cs"]);a=G0-G0.mean(0);b=Q-Q.mean(0);w=(b[:,0]+1j*b[:,1])@np.conj(a[:,0]+1j*a[:,1])/(np.abs(a)**2).sum();p=P-G0.mean(0);q=w*(p[:,0]+1j*p[:,1]);BD.setdefault(n,{})[int(f)]=np.c_[q.real,q.imag]+Q.mean(0)
FIT=list(range(42712,42722));TEST=[42709,42710,42711,42722,42723]
Cn={n:{f:mv(p,h,f) for f in FIT+TEST} for n,(h,p) in S.items()}
for t in json.load(open("lines.json"))["lines"]:
    if t["frame"] in(42704,42716):Cn["my "+t["n"]+("" if t["n"]!="?" else str(t["line"]))]={f:mv(np.array(t["pts"])-[900,0],t["frame"],f) for f in FIT+TEST}
def err(bd,s):
    if np.isnan(s).any():return 99.
    d=np.hypot(*(bd[:,None]-rs(s,60)[None]).transpose(2,0,1)).min(1);return float(d.mean())
if __name__=="__main__":
    out=[]
    for n in BD:
        c0=BD[n][42716];still=np.mean([np.hypot(*(BD[n][f]-c0).T).mean() for f in TEST]);print(n,"if the shadow did not move, test error %.1f px"%still)
        for l,P in Cn.items():
            if min(np.hypot(*np.diff(P[42716][[0,-1]],axis=0).T))<35 or P[42716][:,0].min()>700:continue
            for lamp in("near","far"):
                best=(99,0,0,0)
                for h0 in(0,.5,1,1.5,2,3,4,5):
                    for h1 in(0,.5,1,1.5,2,3,4,5,6):
                        for u in(-10,-5,0,5,10,15,20,25):
                            e=np.mean([err(BD[n][f],cast(P[f],h0,h1,u,lamp)) for f in(42713,42717,42721)])
                            if e<best[0]:best=(e,h0,h1,u)
                e,h0,h1,u=best
                if e>12:continue
                t=np.mean([err(BD[n][f],cast(P[f],h0,h1,u,lamp)) for f in TEST]);out.append((n,t,e,l,lamp,h0,h1,u))
        for o in sorted(q for q in out if q[0]==n)[:14]:print("  %-10s lamp %-5s heights %.1f-%.1f mm lamp shift %+d | slow frames %.1f px, fast frames (not fitted) %.1f px"%(o[3],o[4],o[5],o[6],o[7],o[2],o[1]))
    json.dump(out,open("detect/caster5.json","w"))
