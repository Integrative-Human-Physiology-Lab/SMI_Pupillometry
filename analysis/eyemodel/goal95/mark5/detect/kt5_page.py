# trident lines of clip 5 for the page (T3) + check of its shadow, cast with Valentin's K settings, against the contrast boosted picture
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from kt5 import *
import boost2 as Bo
rs=lambda q,n=30:np.c_[tuple(np.interp(np.linspace(0,1,n),np.linspace(0,1,len(q)),q[:,k]) for k in(0,1))]
T5={str(f):{n:[[round(float(a)+900,1),round(float(c),1)] for a,c in rs(Q.back(q,f))] for n,q in T.items()} for f in b["frames"]};json.dump(T5,open("detect/trident5.json","w"))
J=json.load(open("marks.json"))["fit_clumpA_42718"]
def dark(M,ok,q,s=0):
    t=np.gradient(q,axis=0);n=np.c_[-t[:,1],t[:,0]]/(np.hypot(*t.T)[:,None]+1e-6);z=q+s*n;i=np.round(z-[900,0]).astype(int);k=(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080);z,i=z[k],i[k];k=ok[i[:,1],i[:,0]];return (1-M[i[:,1],i[:,0]])[k]
P=np.arange(-60,61,6);R={}
fr=range(42709,42723)
for f in fr:
    r=Bo.make(f);M=cv2.GaussianBlur(np.where(r["b"],1,r["g"]).astype(np.float32),(0,0),2);ok=~(cv2.dilate(r["b"].astype(np.uint8),np.ones((3,3)))>0)
    L3={n:np.array(q) for n,q in T5[str(f)].items()};bx=box(L3.values())
    for d in(-1,0,1,2):
        for n,q in L3.items():
            c=cast(q,np.maximum(hgt(bx(q))+d,.1),-1,"near");c=c[np.isfinite(c).all(1)]
            if len(c)<4:continue
            c=rs(c,120)
            for s in P:v=dark(M,ok,c,s);R.setdefault((d,n,int(s)),[]).extend(v.tolist())
print("darkness % under the cast trident lines (0 = as cast, else moved sideways by px), frames 10-23")
for d in(-1,0,1,2):
    for n in T:print("height %+d mm"%d,n.rjust(2),"|"," ".join("%d:%.1f"%(s,100*np.mean(R[d,n,int(s)])) if len(R.get((d,n,int(s)),[]))>30 else "%d:-"%s for s in P),"| points",len(R.get((d,n,0),[])))
f=42718;kk=[Q.back(q,f)+[900,0] for q in K.values()];tt=[np.array(q) for q in T5[str(f)].values()];kb,tb=box(kk),box(tt)
from itertools import product
for n,q in T5[str(f)].items():
    q=np.array(q);D=np.hypot(*(q[:,None]-kk[-1][None]).transpose(2,0,1));i,j=np.unravel_index(D.argmin(),D.shape);print("trident",n,"nearest to K's tail %.0f px: K height %.1f mm, trident %.1f mm"%(D[i,j],hgt(kb(kk[-1]))[j],hgt(tb(q))[i]))
p=open("page.html",encoding="utf8").read()
def rep(a,c,n=1):
    global p
    assert p.count(a)==n,(a,p.count(a));p=p.replace(a,c)
rep("const preB=()=>","Object.assign(T3,"+json.dumps(T5,separators=(",",":"))+");const c5=()=>cp()===4&&!!T3[fn()];const preB=()=>")
rep("if(tOn){sel=null;tl=null;if(cp()!==1)go(ix(42639));hide=false}ui()","if(tOn){sel=null;tl=null;if(cp()!==1&&!c5())go(ix(cp()===4?42717:42639));hide=false}ui()")
rep("const cm=()=>preB()&&!!grp","const KS5N=()=>({K:{h0:.8,h1:8,hm:-2.5,ht:-3.1,up:-1},T:{h0:.8,h1:8,hm:-2.5,ht:-3.1,up:-1},lamp:'near'});let kc=2,kSt={5:KS5N()};try{const o=JSON.parse(localStorage.knobsKT5||'null');if(o&&o.K&&o.T)kSt[5]=o}catch(e){}const kSw=()=>{const w=c5()?5:2;if(w!==kc){kSt[kc]=KS;KS=kSt[w];kc=w;kmKey=''}},kSave=()=>{try{localStorage[kc===5?'knobsKT5':'knobsKT']=JSON.stringify(KS)}catch(e){}};const cm=()=>(preB()||c5())&&!!grp")
rep("const kmUI=()=>{const on=cm();","const kmUI=()=>{kSw();const on=cm();")
p=p.replace("try{localStorage.knobsKT=JSON.stringify(KS)}catch(e){}","kSave()").replace("try{localStorage.knobsKT=JSON.stringify(KS)}catch(x){}","kSave()")
p=p.replace("kSt[kc]=KS;KS=kSt[w]","kSt[kc]=KS;KS=kSt[w]")
rep("const n=NEWKS();for(const c of who())","const n=kc===5?KS5N():NEWKS();for(const c of who())")
rep("const PG=l=>{if(!l.g||l.id!=='trident'&&l.id!=='clumpA')return null;","const PG=l=>{if(!l.g||l.id!=='trident'&&l.id!=='clumpA')return null;if(c5()){const o=[],A=(g,H)=>{if(g)for(const q of g)o.push({p:q.p,h:q.uv.map(u=>hf(H,u)),up:H.up})};if(tOn){const g0=grp;grp=2;A(group(),KS.T);grp=g0}if(kOn)A(kgroup(),KS.K);return o.length?o:null}")
rep("if(tOn){grp=2;const g=group();if(g){r+=P(g,'#ff7ad9','Trident');const w=POSS[pi].f[fn()]||T3[fn()];if(w){","if(tOn){grp=2;const g=group();if(g){r+=P(g,'#ff7ad9','Trident');const w=c5()?null:POSS[pi].f[fn()]||T3[fn()];if(w){")
open("page.html","w",encoding="utf8").write(p)
