# clump list per stretch + page view. Two lashes = one clump if they share > 10 % of their length in the lower 60 %, or the end of one touches the lower 60 % of the other (< 9 px). K (clip 2 hairs A B C, clip 5 _test/k) and lashes 3+4 (Valentin's marks) are named from the stored lines.
import sys,json,os,re,glob,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,clipset as Q,lash_all as L
B=pickle.load(open("detect/clipset.pkl","rb"));H2=json.load(open("detect/hairs.json"));MK=json.load(open("marks.json"))
def low(q):return q[int(.4*len(q)):]
def D(a,b):return np.hypot(a[:,None,0]-b[None,:,0],a[:,None,1]-b[None,:,1])
def link(p,q):
    d=D(low(p),low(q));s=max((d.min(1)<7).mean(),(d.min(0)<7).mean());u=p[-1]-p[-8];v=q[-1]-q[-8];c=u@v/(np.hypot(*u)*np.hypot(*v)+1e-6);return s>.17 or (c>.2 and (D(p[-1:],low(q)).min()<9 or D(q[-1:],low(p)).min()<9))
def named(c,I):
    o={}
    if c==1:
        P=[Q.fwd(np.array(v)[:,:2]-[900,0],f) for f in I[::4] if str(f) in H2 for h in "ABC" for v in H2[str(f)][h][:3] if len(v)>5];o["K"]=P
    if c==4:
        P=[]
        for f in(42713,42717,42721):
            for g in json.load(open(f"_test/k_{f}.json"))["g"]:P.append(Q.fwd(np.array(g["p"])-[900,0],f))
        o["K"]=P;o["3+4"]=[Q.fwd(np.array(k)[:,:2]-[900,0],int(f)) for v in MK.values() if isinstance(v,dict) and v.get("name") in("Lash 3","Lash 4") for f,k in v["keys"].items()]
    return o
def clumps(H,c,I):
    n=len(H);lab=list(range(n))
    for i in range(n):
        for j in range(i):
            if link(H[i]["q"],H[j]["q"]):a,b=lab[i],lab[j];lab=[b if t==a else t for t in lab]
    N={}
    for k,P in named(c,I).items():
        P=np.vstack(P);on=[i for i,h in enumerate(H) if (D(low(h["q"]),P).min(1)<9).mean()>.6];N[k]=on
    if c==4 and "K" in N:          # Valentin 2026-12-28: K and the trident only cross in the picture, never join (they move 9-13 px apart in the blink). Trident = the long lines of trident5.json
        T5=json.load(open("detect/trident5.json"));TP=np.vstack([Q.fwd(np.array(q)-[900,0],f) for f in I[8:24:5] for q in T5[str(f)].values()]);N["T"]=[i for i,h in enumerate(H) if i not in N["K"] and (D(h["q"],TP).min(1)<7).mean()>.7]
        KP=np.vstack([Q.fwd(np.array(g["p"])-[900,0],f) for f in(42713,42717,42721) for g in json.load(open(f"_test/k_{f}.json"))["g"]])
        for i,h in enumerate(H):
            if i in N["T"]:continue
            on=lambda q:(D(q,TP).min(1)<6)&(D(q,KP).min(1)>8);h["all"]=[q for q in h["all"] if on(q).sum()*2<25] or [min(h["all"],key=lambda q:on(q).sum())];h["q"]=max(h["all"],key=len)
            if i not in N["K"] and (D(h["q"],KP).min(1)<9).mean()>.6 and h["q"][:,0].mean()>550:N["K"].append(i)
    return lab,N
CO=[(60,230,60),(255,150,40),(255,80,220),(230,230,40),(120,120,255),(40,160,160),(200,120,255),(120,255,190)]
def paint(f,H,lab,N,lines=True):
    o=np.zeros((1080,960,3),np.uint8);o[:,:787]=cv2.cvtColor(np.clip((L.rd(f"f/{f}.png")-8)*1.45,0,255).astype(np.uint8),8)
    if H is None:
        r=L.versions(f);R={}
        for v in (r[0] if r else []):
            if v["ok"] and len(v["q"])>=18 and (v["root"] not in R or len(v["q"])>len(R[v["root"]])):R[v["root"]]=v["q"]
        for q in R.values():cv2.polylines(o,[np.round(q*16).astype(np.int32)],False,(190,190,190),1,16,4)
        cv2.putText(o,"fast lid move: lines from this frame only, clumps unknown",(20,1040),0,.75,(80,255,255),2);return o
    u=[l for l in dict.fromkeys(lab) if lab.count(l)>1];u.sort(key=lambda l:min(h["q"][:,0].mean() for h,t in zip(H,lab) if t==l));nm={i:k for k,v in N.items() for i in v}
    for i,(h,l) in enumerate(zip(H,lab)):
        col=(60,60,255) if nm.get(i)=="K" else (40,210,255) if nm.get(i)=="3+4" else (217,122,255) if nm.get(i)=="T" else CO[u.index(l)%8] if l in u else (190,190,190);w=2 if (i in nm or l in u) else 1
        for q in h["all"]:p=Q.back(q,f);p=p[(p[:,0]<786)&(p[:,0]>=0)];len(p)>2 and cv2.polylines(o,[np.round(p*16).astype(np.int32)],False,col,w,16,4)
    for k,v in N.items():
        if v:e=np.mean([Q.back(H[i]["q"],f)[-1] for i in v],0);cv2.putText(o,k,(int(e[0]),int(e[1])+34),0,.9,(60,60,255) if k=="K" else (217,122,255) if k=="T" else (40,210,255),2,16)
    return o
if __name__=="__main__":
    from sd_label2 import lines,FR
    W={}
    for (c,s),b in B.items():
        H=b["H"];lab,N=clumps(H,c,b["frames"]);b["lab"]=lab;b["named"]=N;u=[l for l in set(lab) if lab.count(l)>1];print("clip",c+1,b["frames"][0],b["frames"][-1],"lashes",len(H),"clumps",sorted([lab.count(l) for l in u]),"| named",{k:([i for i in v],"rule gives same clump" if len({lab[i] for i in v})==1 else "rule splits it",[lab.count(l) for l in {lab[i] for i in v}]) for k,v in N.items()})
        for f in b["frames"]:W[f]=(H,lab,N)
    pickle.dump(B,open("detect/clipset2.pkl","wb"));r=[]
    for f in FR:
        c=lines(f)
        if c is not None and f in W:
            m=np.zeros((1080,787),np.uint8);[cv2.polylines(m,[np.round(Q.back(q,f)).astype(np.int32)],False,1,15) for h in W[f][0] for q in h["all"]];r.append(m[c].mean())
    print("clip 5 traced lash points within 7 px of a line: %.0f %% (worst frame %.0f)"%(100*np.mean(r),100*min(r)));r=[]
    for f in map(int,H2):
        if f in W:
            m=np.zeros((1080,787),np.uint8);[cv2.polylines(m,[np.round(Q.back(q,f)).astype(np.int32)],False,1,15) for h in W[f][0] for q in h["all"]];t=np.zeros_like(m);[cv2.polylines(t,[np.round(np.array(p)[:,:2]-[900,0]).astype(np.int32)],False,1,1) for l in H2[str(f)].values() for p in l];r.append(m[t>0].mean())
    print("clip 2 K/T lines within 7 px: %.0f %% (worst %.0f)"%(100*np.mean(r),100*min(r)))
    for c,f in L.V.L:cv2.imwrite(f"v/clumplines/{f}.png",paint(f,*W.get(f,(None,None,None))))
    print("frames without lines",sum(f not in W for c,f in L.V.L));T=[cv2.imread(f"v/clumplines/{f}.png")[330:830,:787] for f in(50010,42613,42620,42640,42955,42985,42709,42721)];cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+2]) for i in(0,2,4,6)]))
