# Light + lash heights from the shadow as an AREA, single still frames (10, 16, 32), eye ball where it was measured in each frame, iris and lashes masked, thrown shadow blurred. No averaging, no hand-placed stripes.
# Fit on two frames, predict the third. Controls: lashes mirrored left-right (same shapes, same freedom).
import sys,json,time,itertools,warnings;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"];warnings.filterwarnings("ignore")
import numpy as np,cv2
import shadow_engine as SE
from outline_single import dark
from multiprocessing import Pool
FR=["42618","42624","42640"];X0,X1,Y0,Y1,S=240,784,300,860,4
HR=json.load(open("detect/hairs.json"));MS=json.load(open("detect/missing.json"));PO=json.load(open("detect/clip2_pose.json"));T0=np.array(SE.G["T"][1]);p10=np.array(PO["10"]["pup"]["T"])
BALL={f:T0+np.r_[np.array(PO[str(int(f)-42608)]["pup"]["T"])-p10,0] for f in FR}
def rs(q,n):q=np.array(q,float);L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.linspace(0,L[-1],n);return np.c_[np.interp(u,L,q[:,0]),np.interp(u,L,q[:,1])]
def lashes():
    from missing import carry
    a={r:[np.array(l["p"]) for l in v] for r,v in MS.items()};lo=np.vstack([a["42617"][2],[(396,541)],a["42617"][4][3:]]);sh=np.vstack([a["42617"][2],[(396,541),(397,560)]]);k0=a["42648"][0];k1=a["42648"][1];tip=k1[k1[:,0]>505]
    src={"42618":("42617",lo,sh),"42624":("42623",lo+[-15,-117],sh+[-15,-117]),"42640":("42648",np.vstack([k0,tip[:3],a["42648"][2]]),np.vstack([k0,tip]))};o={}
    for f,(ref,l,s) in src.items():
        g=carry(ref,f);o[f]={**{h:[np.array(q)-[900,0] for q in HR[f][h][:4 if h!="F" else 3]] for h in "ABCDEF"},"L":[g(l)],"S":[g(s)]}
    return o
LA=lashes();NM="ABCDEFLS";PRT=dict(zip(NM,("a","b","c","18","?","19","left long","left short")))
def observe(f):
    g=cv2.imread(f"f/{f}.png",0).astype(np.float32);s,d=dark(g);n=str(int(f)-42608);ok=np.ones(s.shape,bool)[:,:787];bad=np.zeros((1080,787),np.uint8);low=np.zeros(787)
    for h,v in LA[f].items():
        for q in v[1:2] if len(v)>1 else v:
            cv2.polylines(bad,[q.astype(np.int32)],False,1,13)
            for x,y in rs(q,200):
                x=int(np.clip(x,0,786));low[x]=max(low[x],y)
    cv2.polylines(bad,[np.array(json.load(open("detect/lash5.json"))[f],float).astype(np.int32)-[900,0]],False,1,13) if f in json.load(open("detect/lash5.json")) else 0
    j=np.where(low>0)[0];low=np.interp(np.arange(787),j,low[j]);low=cv2.dilate(low.astype(np.float32)[None],np.ones((1,9)))[0]
    Y,X=np.mgrid[:1080,:787];c=np.array(PO[n]["pupil"][:2])-[900,0];ok&=np.hypot(X-c[0],Y-c[1])>435    # iris + its dark ring (limbus ~403 px, blurred)
    ok&=(Y>low[None]+11)&(bad==0)&(Y<Y1-10)&(X>X0)&(X<X1-12);ok&=cv2.dilate((g[:,:787]>150).astype(np.uint8),np.ones((15,15)))==0
    # real lashes that are not part of the test: every long end (lower line to the glint), and the lash roots left of the left clump
    lg=np.zeros((1080,787),np.uint8)
    for h,v in LA[f].items():
        for q in v:cv2.polylines(lg,[q.astype(np.int32)],False,1,23)
    q=max(LA[f]["D"],key=lambda q:q[-1][1]);e=q[-1]-q[-12];cv2.line(lg,tuple(int(x) for x in q[-1]),tuple(int(x) for x in q[-1]+e/np.hypot(*e)*140),1,27);ok&=lg==0;ok&=Y>{"42618":500,"42624":395,"42640":300}[f]
    r_=np.vstack([v[2] if len(v)>2 else v[0] for h,v in LA[f].items() if h=="F"]);xx=np.interp(np.arange(1080),r_[:,1],r_[:,0],left=9e3,right=9e3);ok&=X<xx[:,None]-14;ok&=~((X>q[:,0].max()-6))
    # only the white well above the lower lid
    ok&=Y<{"42618":760,"42624":700,"42640":800}[f];o=cv2.resize(ok[Y0:Y1,X0:X1].astype(np.uint8),None,fx=1/S,fy=1/S,interpolation=0)>0;k_,l_,st_,_=cv2.connectedComponentsWithStats(o.astype(np.uint8));o=np.isin(l_,[i for i in range(1,k_) if st_[i,4]>=150]);D=cv2.resize(d[Y0:Y1,X0:X1].astype(np.float32),None,fx=1/S,fy=1/S,interpolation=3);return D,o
def hp(M,ok,W):b=cv2.GaussianBlur(M*ok,(0,0),14);return (M-b/W)[ok]
OB={}
for f in FR:
    D,o=observe(f);k=o.astype(np.float32);W=cv2.GaussianBlur(k,(0,0),14)+1e-6;OB[f]=dict(D=D,ok=o,k=k,W=W,y=hp(D,o,W))
HZ=np.array([.3,1.,1.8,2.7,3.7,4.8,6.,7.5]);KN=np.array([(a,b,c) for a in HZ for b in HZ for c in HZ if abs(a-2*b+c)<=1.6 and abs(a-c)<=5]);u=np.linspace(0,1,24);BB=np.c_[np.clip(1-2*u,0,None),1-np.abs(2*u-1),np.clip(2*u-1,0,None)];HP=KN@BB.T
def Ld(az,el,d=90):a,e=np.radians(az),np.radians(el);return T0+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
SHIFT={2:55,3:-55,4:90,5:-90}      # control: same lashes moved sideways; 9 = ball kept still
def shapes(f,h,v,L,mir):       # -> hyp x pixels, high-passed thrown shadow of one lash version at every height profile
    q=LA[f][h][v]
    if mir in SHIFT:q=q+[SHIFT[mir],0]
    if mir==1:m=np.mean([w[0][:,0].mean() for w in LA[f].values()]);q=np.c_[2*m-q[:,0],q[:,1]]
    q=rs(q,24)+[900,0];SE.T_=T0 if mir==9 else BALL[f];T=np.stack([SE.cast(q,np.full(24,z),L)-[900,0] for z in HZ],1);i=np.clip(np.searchsorted(HZ,HP)-1,0,len(HZ)-2);w=((HP-HZ[i])/(HZ[i+1]-HZ[i]))[...,None];J=np.arange(24)[None];P=T[J,i]*(1-w)+T[J,i+1]*w;O=OB[f];out=np.zeros((len(P),len(O["y"])),np.float32)
    for k,p in enumerate(P):
        p=p[np.isfinite(p).all(1)]
        if len(p)<3:continue
        M=np.zeros(O["ok"].shape,np.uint8);cv2.polylines(M,[np.round((p-[X0,Y0])/S*16).astype(np.int32)],False,255,3,cv2.LINE_AA,4)
        if M.any():out[k]=hp(cv2.GaussianBlur(M.astype(np.float32)/255,(0,0),1.6),O["k"].astype(bool),O["W"])
    return out
def fit(X,F,it=3):             # X[f][(h,v)] ; coordinate descent on height profile + version + strength >= 0, shared over the frames F
    r={f:OB[f]["y"].copy() for f in F};st={h:None for h in NM};amp={h:0. for h in NM}
    for _ in range(it):
        for h in NM:
            if st[h]:
                for f in F:r[f]=r[f]+amp[h]*X[f][(h,min(st[h][0],len(LA[f][h])-1))][st[h][1]]
            best=(0,None,0)
            for v in range(len(LA[FR[0]][h])):
                n=sum(X[f][(h,v)]@r[f] for f in F);d=sum((X[f][(h,v)]**2).sum(1) for f in F)+.3;a=np.clip(n/d,0,.35);g=2*a*n-a*a*d;k=int(g.argmax())
                if g[k]>best[0]:best=(float(g[k]),(v,k),float(a[k]))
            st[h],amp[h]=best[1],best[2]
            if st[h]:
                for f in F:r[f]=r[f]-amp[h]*X[f][(h,st[h][0])][st[h][1]]
    return st,amp
def pred(X,f,st,amp):return sum((amp[h]*X[f][(h,st[h][0])][st[h][1]] for h in NM if st[h]),np.zeros(len(OB[f]["y"]),np.float32))
cc=lambda a,b:float(((a-a.mean())*(b-b.mean())).sum()/(np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-9))
def one(job):
    (kind,arg),mir=job;L=Ld(*arg) if kind=="dir" else SE.LAMP[arg];X={f:{(h,v):shapes(f,h,v,L,mir) for h in NM for v in range(len(LA[f][h]))} for f in FR};o=[]
    for t in range(3):
        F=[f for i,f in enumerate(FR) if i!=t];st,a=fit(X,F);o.append((np.mean([cc(pred(X,f,st,a),OB[f]["y"]) for f in F]),cc(pred(X,FR[t],st,a),OB[FR[t]]["y"])))
    st,a=fit(X,FR);return (kind,arg),mir,o,[cc(pred(X,f,st,a),OB[f]["y"]) for f in FR],{h:(st[h][0],KN[st[h][1]].tolist(),round(a[h],3)) if st[h] else None for h in NM}
GR=[("dir",(az,el)) for az in range(-80,81,10) for el in range(-20,51,10)]+[("lamp",k) for k in SE.LAMP]
if __name__=="__main__":
    print("height profiles",len(KN),"| white used per frame",{int(f)-42608:int(OB[f]["ok"].sum()) for f in FR},"| ball",{int(f)-42608:BALL[f].round(2).tolist() for f in FR});t=time.time();r=one((("dir",(-30,10)),0));print("one light %.0f s"%(time.time()-t),[tuple(round(x,2) for x in q) for q in r[2]])
    if len(sys.argv)>1:sys.exit()
    with Pool(3) as P:R=P.map(one,[(g,m) for m in(0,1) for g in GR],chunksize=2)
    import pickle;pickle.dump(R,open("detect/area_fit.pkl","wb"))
    for m,n in((0,"real"),(1,"mirrored lashes")):
        Q=[r for r in R if r[1]==m];Q.sort(key=lambda r:-np.mean([q[1] for q in r[2]]));print("\n"+n,"| unseen frame, all lights: median %.2f"%np.median([np.mean([q[1] for q in r[2]]) for r in Q]))
        for r in Q[:6]+[r for r in Q if r[0][0]=="lamp"]:print("  ",r[0][1],"unseen %.2f"%np.mean([q[1] for q in r[2]]),"(10: %.2f, 16: %.2f, 32: %.2f)"%tuple(q[1] for q in r[2]),"fitted %.2f"%np.mean([q[0] for q in r[2]]))
