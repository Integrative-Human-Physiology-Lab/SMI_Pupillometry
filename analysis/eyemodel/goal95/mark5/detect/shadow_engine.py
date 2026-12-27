# Shadow of a K x T version on the eye, all frames, one lamp, one set of heights (his sheet: height by position in the clump). Score = correlation of the shadow pattern with the picture on the white (same high-pass on both).
import json,re,sys,numpy as np,cv2
P=open("page_v_before_ends.html",encoding="utf8").read();G=json.load(open("geom.json"));pos,fwd,rt,up_=(np.array(G[k]) for k in("pos","fwd","rt","up"));F_,W_,H_,R_=G["F"],G["W"],G["H"],G["R"];T_=np.array(G["T"][1]);LAMP={k:np.array(v) for k,v in G["L"].items()}
def js(n,end):
    i=P.index("const "+n+"=")+len(n)+7;d=json.JSONDecoder();return d.raw_decode(P[i:])[0]
KPO=js("KPO","");KB=js("KB_","");i_=P.index(",TPO=")+5;TPO=json.JSONDecoder().raw_decode(P[i_:])[0]
def kv(i,f):
    d=(KPO[i].get("d") or {}).get(f);b=KB[f]
    if not d:return b
    o={k:v for k,v in b.items() if k not in d["r"] and k not in d["a"]};o.update(d["a"]);return o
def U(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def hit(o,d,r):c=o-T_;B=(c*d).sum(-1);q=B*B-(c*c).sum(-1)+r*r;return -B-np.sqrt(np.where(q>0,q,np.nan))
def cast(p,h,L):          # p raw px, h height mm -> raw px of the shadow
    sx=W_-1-(p[:,0]-235);sy=H_-p[:,1];d=U(fwd+((sx-W_/2)/F_)[:,None]*rt+((sy-H_/2)/F_)[:,None]*up_);X=pos+hit(pos[None],d,R_+h)[:,None]*d;r=U(X-L);Y=L+hit(L[None],r,R_)[:,None]*r;c=Y-pos;z=c@fwd;return np.c_[W_-1-(W_/2+F_*(c@rt)/z)+235,H_-(H_/2+F_*(c@up_)/z)]
def uv(Q,B):a,b=B.min(0),B.max(0);return np.clip((Q-a)/(b-a),0,1)
def hf(u,h):return np.maximum(0,h[0]+(h[1]-h[0])*u[:,1]+4*u[:,1]*(1-u[:,1])*h[2]+(u[:,0]-.5)*h[3])
HK=(1.8,4.2,-.9,.2);HT=(1.8,4.2,.3,.4)
BK={f:np.vstack([np.array(q) for k,q in KB[f].items() if k!="s7"]) for f in KB};BT={f:np.vstack([np.array(q) for q in TPO[3]["f"][f].values()]) for f in TPO[3]["f"]}
A_,B_,C_=([str(42608+i) for i in r] for r in(range(5,12),range(13,18),range(29,42)))
BX=dict(x0=250,x1=700);IM={}
def im(f):
    if f in IM:return IM[f]
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.3);bad=np.zeros(g.shape,np.uint8)
    for i in range(len(KPO)):
        for q in kv(i,f).values():cv2.polylines(bad,[(np.array(q)-[900,0]).astype(np.int32)],False,1,13)
    for t in TPO:
        for q in t["f"][f].values():cv2.polylines(bad,[(np.array(q)-[900,0]).astype(np.int32)],False,1,13)
    bad|=cv2.dilate((g>150).astype(np.uint8),np.ones((11,11)));env=np.full(960,0.)
    ks=np.vstack([np.array(q) for q in KB[f].values()]+[np.array(q) for q in TPO[3]["f"][f].values()])-[900,0]
    x=np.clip(ks[:,0].astype(int),0,959);np.maximum.at(env,x,ks[:,1]);j=np.where(env>0)[0];env=np.interp(np.arange(960),j,env[j]);env=cv2.dilate(env.astype(np.float32).reshape(1,-1),np.ones((1,15))).ravel();lo=float(BK[f][:,1].min());env[:]=np.maximum(env,lo+82)
    yy=np.arange(1080)[:,None];ok=(bad==0)&(yy>env[None]+3)&(yy<790);ok[:,:BX["x0"]]=False;ok[:,BX["x1"]:]=False
    y0=int(max(lo-30,0));w=ok.astype(np.float32);bl=lambda z:cv2.GaussianBlur(z,(0,0),15);W=bl(w)+1e-6;h=np.where(ok,1-g/np.maximum(bl(g*w)/W,1),0)
    IM[f]=dict(h=h[y0:800,240:710].astype(np.float32),ok=ok[y0:800,240:710],y0=y0,W=W[y0:800,240:710]);return IM[f]
def hmap(f,L,w=5,s=2.2):
    I=im(f);m=np.zeros(I["h"].shape,np.uint8)
    for q in L:
        q=q[np.isfinite(q).all(1)]
        if len(q)>1:cv2.polylines(m,[np.round((q-[1140,I["y0"]])*16).astype(np.int32)],False,255,w,cv2.LINE_AA,4)
    m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s);k=I["ok"].astype(np.float32);return m-cv2.GaussianBlur(m*k,(0,0),15)/I["W"]
def lines(f,ki,ti,hk,ht,L):
    o=[]
    if ki is not None:
        for q in kv(ki,f).values():q=np.array(q,float);o.append(cast(q,hf(uv(q,BK[f]),hk),L))
    if ti is not None:
        for q in TPO[ti]["f"][f].values():q=np.array(q,float);o.append(cast(q,hf(uv(q,BT[f]),ht),L))
    return o
def cor(f,m):
    I=im(f);a=m[I["ok"]];b=I["h"][I["ok"]];a=a-a.mean();b=b-b.mean();n=np.sqrt((a*a).sum()*(b*b).sum());return float((a*b).sum()/n) if n>1e-6 and (a*a).sum()>1e-3 else 0.
def lamp(up,which="far"):return LAMP[which]+np.array([0,up,0])
def score(F,ki,ti,hk=HK,ht=HT,L=None):return float(np.mean([cor(f,hmap(f,lines(f,ki,ti,hk,ht,L))) for f in F]))
