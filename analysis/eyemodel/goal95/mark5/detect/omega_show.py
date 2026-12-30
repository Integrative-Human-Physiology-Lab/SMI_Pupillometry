# picture of the best-by-fit version: lashes and predicted shadows in one open and three blink frames
import sys,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,torch,cv2,omega2 as A
A.init();g=pickle.load(open("detect/omega3.pkl","rb"))["real"][0];o=A.option(g["seed"]);o["Q"],o["S"]=g["o"]["Q"],g["o"]["S"];o["ext"]=np.array(g["ext"]);o["root"]=1.36;X=A.shape(o,{k:torch.tensor(g[k]) for k in("tip","b","c")});I=[]
for f in(42717,42706,42708,42725):
    if f in A.BL:k=A.BL.index(f);Y=A.O.posed(X,g["wb"][k:k+1],g["tb"][k:k+1])
    else:k=A.OD.index(f) if f in A.OD else None;Y=X[None] if f==A.d["f0"] else A.O.posed(X,g["wo"][k:k+1],g["to"][k:k+1])
    u=A.O.proj(Y)[0].numpy();q,h=A.O.shadow(Y);q=q[0].numpy();h=h[0].numpy();im=cv2.imread(f"v/shadowboost/{f}.png");raw=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),180)),8);plain=im.copy()
    for i,n in enumerate(g["names"]):
        c=(80,220,255) if n[0]=="K" else (217,122,255) if n[:3]=="tri" else (120,255,120);cv2.polylines(raw,[np.round(u[i]*16).astype(np.int32)],False,c,1,16,4);z=q[i][h[i]]
        if len(z)>1:cv2.polylines(im,[np.round(z*16).astype(np.int32)],False,c,1,16,4)
    t="frame %d %s"%(f-42699,"BLINK, shadows never seen by the fit" if f in A.BL else "open");r=[w[470:830,280:787].copy() for w in(raw,plain,im)];cv2.putText(r[0],t,(6,350),0,.55,(255,255,255),1,16);I.append(np.hstack(r))
cv2.imwrite("nets/omega_best.png",cv2.resize(np.vstack(I),None,fx=1.25,fy=1.25,interpolation=2))
