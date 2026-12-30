# four thin lashes right of the trident (clip 5 frame 8): settle on the lash detector, follow, and cast with lamp 1 for a range of tip heights
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import kboth as B
B.init();kt5,np,cv2,Q=B.kt5,B.np,B.cv2,B.kt5.Q;f0=42707;t=np.linspace(0,1,40)
H={"1":[(648,632),(665,662),(680,690),(697,718)],"2":[(655,645),(685,672),(720,692)],"3":[(655,628),(690,650),(725,675),(760,698)],"4":[(598,562),(630,585),(660,606),(700,630)]}
def rs(p,m=40):
    p=np.array(p,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];s=np.linspace(0,d[-1],m);return np.c_[np.interp(s,d,p[:,0]),np.interp(s,d,p[:,1])]
N=lambda f:cv2.GaussianBlur(cv2.imread(f"v/lashnet/{f}.png")[:,:,:3].max(2).astype(np.float32),(0,0),1.2)
def settle(G,E,w=6):
    d=np.gradient(G,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];n=np.c_[-d[:,1],d[:,0]];s=np.arange(-w,w+1);I=np.round(G[:,None]+s[None,:,None]*n[:,None]).astype(int);V=E[I[...,1].clip(0,1079),I[...,0].clip(0,786)];V=cv2.GaussianBlur(V,(1,9),3);c=np.polyfit(t,s[V.argmax(1)],2);return G+np.polyval(c,t)[:,None]*n
val=lambda q,E,d=0:float(E[q[:,1].round().astype(int).clip(0,1079),(q[:,0]+d).round().astype(int).clip(0,786)].mean())
E0=N(f0);H={k:settle(rs(p),E0) for k,p in H.items()};C={k:Q.fwd(q,f0) for k,q in H.items()};print("strength of each lash in the detector (beside it) by frame")
for k in H:print(k,{f-42699:(round(val(Q.back(C[k],f),N(f))),round(np.mean([val(Q.back(C[k],f),N(f),d) for d in(-14,14)]))) for f in(42702,42705,42707,42709,42711,42714,42717,42720)})
f=42715;S,ok=B.S[f];im=cv2.imread(f"v/shadowboost/{f}.png");kt5.GE["T"][4]=[-2.27,-.49,0];CO={"1":(120,255,120),"2":(80,220,255),"3":(255,170,90),"4":(217,122,255)}
for k in H:
    q=Q.back(C[k],f);cv2.polylines(im,[np.round(q*16).astype(np.int32)],False,CO[k],1,16,4);o=[]
    for tip in(1.5,2.5,3.5,5):
        c=kt5.cast(q+[900,0],1.36+(tip-1.36)*t,0,"near")-[900,0];c=c[np.isfinite(c).all(1)]
        if len(c)<5:o.append((tip,"no landing"));continue
        i=np.round(c).astype(int);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];z=ok[i[:,1],i[:,0]];o.append((tip,c[0].round().tolist(),c[-1].round().tolist(),"clear %.0f%% dark %.1f"%(100*z.mean(),S[i[:,1],i[:,0]][z].mean() if z.sum()>4 else np.nan)))
        cv2.polylines(im,[np.round(c*16).astype(np.int32)],False,CO[k],2,16,4)
    print(k,"shadow from / to",o)
b=cv2.cvtColor(cv2.createCLAHE(4,(8,8)).apply(np.minimum(cv2.imread(f"f/{f0}.png",0),170)),8)
for k,q in H.items():
    cv2.polylines(b,[np.round(q*16).astype(np.int32)],False,CO[k],1,16,4);cv2.putText(b,k,tuple(int(v) for v in q[-1]+[4,4]),0,.6,CO[k],2,16)
a=[b[480:830,330:787],im[480:830,330:787]]
for w,s in zip(a,("frame 8: the four lashes","frame 16: where their shadows can fall")):cv2.putText(w,s,(6,340),0,.55,(255,255,255),1,16)
cv2.imwrite("nets/four_lashes.png",cv2.resize(np.hstack(a),None,fx=2,fy=2,interpolation=2));json.dump({k:C[k].tolist() for k in C},open("detect/four_lashes.json","w"))
