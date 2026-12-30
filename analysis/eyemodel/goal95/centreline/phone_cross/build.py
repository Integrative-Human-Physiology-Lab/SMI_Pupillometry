import numpy as np,cv2,json
from scipy.spatial import cKDTree
rng=np.random.default_rng(7);S=json.load(open("../crossings_T.json"))["sites"];Z=np.load("../stack_T.npz");I=np.nan_to_num(Z["mean"]).astype(np.float32);print(Z.files,I.shape)
o=np.r_[rng.permutation(20),20+rng.permutation(len(S)-20)];out=[];key=[];ids=rng.permutation(900)[:len(S)]+100
for j,cid in zip(o,ids):
    s=S[j];C=s["candidates"];A=np.vstack([np.array(l) for c in C for l in c["polylines"]]);lo,hi=A.min(0),A.max(0);m=(lo+hi)/2
    W=int(np.ceil(max(96,(hi-lo)[0]+36,((hi-lo)[1]+36)*4/3)));W=int(W*2.6);W+=W%4 and 4-W%4;H=W*3//4;x0,y0=(np.round(m-[W/2,H/2])).astype(int)
    P=cv2.copyMakeBorder(I,150,150,150,150,cv2.BORDER_CONSTANT,value=0);g=P[y0+150:y0+150+H,x0+150:x0+150+W];v=g[g>0];a,b=np.percentile(v,[.5,95]);g=np.clip((g-a)/(b-a)*235,0,255).astype(np.uint8);f=720/W
    cv2.imwrite(f"site/c/{cid}.jpg",cv2.resize(g,(720,540),interpolation=cv2.INTER_CUBIC),[1,88])
    arms=[c for c in C if c["joins"]==0][0]["polylines"];T=[cKDTree(np.array(l)) for l in arms];opts=[]
    for c in C:
        used=set();L=[]
        for l in sorted(c["polylines"],key=len,reverse=True):
            l=np.array(l);sc=[(-(t.query(l)[0]<1.5).sum(),i) for i,t in enumerate(T)];sc=[x for x in sorted(sc) if x[1] not in used];i=sc[0][1] if sc else len(T);used.add(i)
            q=(l-[x0,y0]+.5)*f;q=np.vstack([q[::3],q[-1:]]);L.append([i,q.round(1).tolist()])
        opts.append(L)
    out.append(dict(id=int(cid),o=opts));key.append(dict(id=int(cid),site=s["id"],cands=[c["cand"] for c in C]))
json.dump(key,open("key.json","w"));h=open("page.html",encoding="utf8").read().replace("/*CARDS*/[]",json.dumps(out,separators=(",",":"))).replace("/*OFF*/{}",json.dumps(json.load(open("motion.json"))["off"],separators=(",",":")));open("site/index.html","w",encoding="utf8").write(h)
COL=[(92,255,77),(255,77,255),(255,220,60),(60,220,255),(60,140,255),(80,80,255),(255,140,120),(255,255,255),(150,255,200),(200,160,255)]
rows=[]
for c in out[:9]:
    im=cv2.imread(f"site/c/{c['id']}.jpg");r=[im]
    for L in c["o"][:4]:
        q=im.copy()
        for i,l in L: cv2.polylines(q,[np.int32(l)],False,COL[i%10],4,cv2.LINE_AA);[cv2.circle(q,tuple(np.int32(l[e])),7,COL[i%10],-1) for e in(0,-1)]
        r.append(q)
    r+= [im*0]*(5-len(r));rows.append(np.hstack([cv2.resize(x,(300,225)) for x in r]))
cv2.imwrite("sheet.png",np.vstack(rows))
