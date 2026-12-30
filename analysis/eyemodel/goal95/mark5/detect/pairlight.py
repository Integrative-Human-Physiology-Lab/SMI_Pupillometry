# light from lash-shadow pairs. Lash 3D from the seven-lash fit (heights may be corrected by a + b*s, shared); fit light + a,b on frames 8,11; predict stripes in 13,15,17
import sys,itertools;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/seven.py").read().split("import time\n")[0].replace("return b.cost,e,","globals().update(FZ=z,FMO=mo,FF_=F);return b.cost,e,")
exec(src)
S={k:{int(f):np.array(p,float) for f,p in v.items()} for k,v in json.load(open("detect/stripes2.json")).items()}
def shadow(X,L):      # L unit vector towards the light; hit of the ray X - t L with the 12 mm eye (first hit), nan if missed
    d=X-T;b=(d*L).sum(1);c=(d**2).sum(1)-144;q=b*b-c;t=b-np.sqrt(np.where(q>0,q,np.nan));return X-np.where(t<0,0,t)[:,None]*L
def Ld(az,el):a,e=np.radians(az),np.radians(el);return np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def curve(X11,mo,a,b,f):
    p=proj(X11);h=np.linalg.norm(X11-T,axis=1)-12;s=np.linspace(0,1,len(X11));X,_=lift(p,np.clip(h+a+b*s,.02,8));return place(X,mo[f],True) if False else (Ro.from_rotvec(mo[f][:3]).apply(X-T)+T+mo[f][3:])
def dist(st,sh):
    ok=np.isfinite(sh).all(1)
    if ok.sum()<8:return np.full(12,60.)
    q=proj(sh[ok]);r=rs(st,12);return np.minimum(np.linalg.norm(r[:,None]-q[None],axis=2).min(1),60)
def run(model,pairs,fit_f,test_f):
    XC,mo=model;G=[]
    for az in range(-80,81,10):
        for el in range(-20,81,10):
            for a,b in((0,0),(1,0),(0,2),(2,-2)):
                c=np.mean([dist(S[k][f],shadow(curve(XC[l],mo,a,b,f),Ld(az,el))).mean() for l,k in pairs for f in fit_f]);G.append((c,az,el,a,b))
    G.sort();best=None
    for g in G[:5]:
        s=LS(lambda q:np.concatenate([dist(S[k][f],shadow(curve(XC[l],mo,q[2],q[3],f),Ld(q[0]*30,q[1]*30))) for l,k in pairs for f in fit_f]+[.6*q[2:]]),[g[1]/30,g[2]/30,g[3],g[4]],diff_step=.02,loss="soft_l1",f_scale=3,max_nfev=40);best=s if best is None or s.cost<best.cost else best
    q=best.x;e=lambda fr:round(float(np.mean([dist(S[k][f],shadow(curve(XC[l],mo,q[2],q[3],f),Ld(q[0]*30,q[1]*30))).mean() for l,k in pairs for f in fr])),1)
    return dict(fit=e(fit_f),pred=e(test_f),az=round(q[0]*30),el=round(q[1]*30),a=round(q[2],1),b=round(q[3],1),q=q)
if __name__=="__main__":
    MD={}
    for nm,to in(("with 40",K7),("without 40",None)):
        c,e,_=go(N7,to);XC={a:BZ@FZ[15*i:15*i+15].reshape(5,3) for i,a in enumerate(N7)};MD[nm]=(XC,{f:FMO(FZ,f).copy() for f in(8,11,13,15,17)});print(nm,"cost %.0f"%c,"heights in 11, root/mid/tip",{a:(np.linalg.norm(XC[a]-T,axis=1)-12)[[0,25,49]].round(1).tolist() for a in("64","65","66","67")})
    json.dump({n:[{a:x.tolist() for a,x in m[0].items()},{str(f):v_.tolist() for f,v_ in m[1].items()}] for n,m in MD.items()},open("detect/pair_models.json","w"))
    for nm,m in MD.items():
        for lab,pr in(("64-S3, 65-S4 (proposed)",(("64","S3"),("65","S4"))),("64-S4, 65-S3 swapped",(("64","S4"),("65","S3"))),("64-S2, 65-S3 shifted",(("64","S2"),("65","S3"))),("64-S1, 65-S2",(("64","S1"),("65","S2"))),("65-S3, 66-S4",(("65","S3"),("66","S4"))),("64-S2,65-S3,66-S4",(("64","S2"),("65","S3"),("66","S4")))):
            r=run(m,pr,(8,11),(13,15,17));r.pop("q");print(nm,"|",lab,r,flush=True)
