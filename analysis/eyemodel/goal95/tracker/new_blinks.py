"""16 blinks nobody has tuned on -> a second data folder (LASH_DATA) with the same layout. rules fixed before looking (2026-12-30 01:25): BN_070622 LEFT, blink list BLINKS/, kind full, frames 20000-73000 (after the headset re-seat), nothing else within 25 frames, not the five marking clips, seed 1230. clip = 22 frames before the lowest .. 24 after."""
import os,sys,json,shutil,numpy as np,cv2
sys.path[:0]=["C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis"];import lash_line as LL,lid_follow as LF
OLD="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/";N=OLD+"new_blinks/";M=N+"centreline/mark5/";RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
for d in("centreline/mark5/f","centreline/mark5/detect","centreline/mark5/nets","blend","idcard","tracker"):os.makedirs(N+d,exist_ok=True)
R=json.load(open("D:/Komisaruk_Lab/Iris Study/BLINKS/BN_070622_LEFT_blinks.json"))["recordings"][0];E=sorted(R["events"],key=lambda e:e["min_f"]);USED=[(49993,50049),(42609,42650),(42943,43008),(63449,63530),(42700,42738)];ok=[]
for i,e in enumerate(E):
    a,b=e["min_f"]-22,e["min_f"]+24
    if e["kind"]!="full" or not 20000<e["min_f"]<73000:continue
    if i and E[i-1]["end_f"]>e["start_f"]-25 or i+1<len(E) and E[i+1]["start_f"]<e["end_f"]+25:continue
    if any(a<=q and b>=p for p,q in USED) or a<49380<=b:continue
    ok.append((a,b,e["min_f"]))
P=sorted(ok[i] for i in np.random.default_rng(1230).choice(len(ok),16,replace=False));print(len(E),"blinks in the list,",len(ok),"fit the rules, chosen",[p[2] for p in P],flush=True)
need={f:c for c,(a,b,_) in enumerate(P) for f in range(a,b+1)};chk={42609,49993} ;got=0
for part in R["parts"]:          # read in order, never jump (Cloner videos)
    cap=cv2.VideoCapture(RAW+part["file"]);i=part["first_frame"];last=max([f for f in list(need)+list(chk) if f<i+part["decoded"]],default=-1)
    while i<=last:
        if i in need or i in chk:
            r,im=cap.read();g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)[:,900:1860]
            if i in need:cv2.imwrite(M+f"f/{i}.png",g);got+=1
            if i in chk:print("frame",i,"same as the old picture: biggest difference",int(np.abs(g.astype(int)-cv2.imread(OLD+f"centreline/mark5/f/{i}.png",0)).max()),flush=True)
        elif not cap.grab():print("stopped at",i);break
        i+=1
print("frames written",got,"of",len(need),flush=True);FR=[[c,f] for f,c in sorted(need.items())];json.dump(FR,open(M+"frames.json","w"))
q=LL.LashLine("D:/Komisaruk_Lab/Iris Study/WHISKERAS/gui_records_test2/BN_070622_LEFT_lid_clip2");p=np.array(q.P["top"][0])-[900,0];x=np.arange(2.,772,4);ref=LF.reference(cv2.imread(OLD+"centreline/mark5/f/42609.png",0)[:,:787],x,LL.curve(p,x));X=np.arange(787.);T={};m={}
for _,f in FR:y,m[f]=LF.find(ref,cv2.imread(M+f"f/{f}.png",0)[:,:787]);T[f]=np.interp(X,x,y)
np.savez(N+"blend/top.npz",f=list(T),top=np.array(list(T.values())),match=[m[f] for f in T]);old=np.load(OLD+"blend/top.npz");om={int(f):v for f,v in zip(old["f"],old["match"])};OF=json.load(open(OLD+"centreline/mark5/frames.json"));print("old clips, middle match",[round(float(np.median([om[f] for c,f in OF if c==k])),2) for k in range(5)]);low={};S=[]
for c in range(16):
    F=[f for k,f in FR if k==c];h=np.array([T[f].mean() for f in F]);low[c]=int(np.argmax(np.convolve(np.pad(h,1,mode="edge"),np.ones(3)/3,"valid")));print("blink",c,"lowest",F[low[c]],"list says",P[c][2],"match middle %.2f worst %.2f, lid %d -> %d px"%(np.median([m[f] for f in F]),min(m[f] for f in F),h[:8].mean(),h[low[c]]));r=[]
    for f in(F[4],F[low[c]],F[-4]):b=cv2.cvtColor(np.clip(cv2.imread(M+f"f/{f}.png",0)[:,:787]*1.6,0,255).astype(np.uint8),8);cv2.polylines(b,[np.c_[X,T[f]].round().astype(np.int32)],False,(0,150,255),5);r.append(cv2.resize(b,(200,274),interpolation=cv2.INTER_AREA))
    S.append(np.hstack(r))
json.dump(low,open(M+"low.json","w"));cv2.imwrite(N+"new_blinks.png",np.vstack([np.hstack(S[i:i+4]) for i in range(0,16,4)]));shutil.copy(OLD+"centreline/mark5/detect/layer_data.pkl",M+"detect/");print("NEWDONE")
