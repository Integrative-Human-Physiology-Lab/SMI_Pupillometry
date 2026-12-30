import pickle,numpy as np,cv2,os
d=pickle.load(open("detect/clean_list.pkl","rb"))
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s[s.index("def affs"):s.index("def strips")]);AF=affs();fs=[f for f in(52391,55637) if f in AF]
R=[]
for f in fs[:2]:
    p=("fresh2/" if f>=56000 else "fresh/")+f"{f}.png";I=cv2.imread(p if os.path.exists(p) else f"f/{f}.png",0);Q=[np.c_[np.asarray(l,float),np.ones(len(l))]@AF[f] for l in d["L"]];A=np.concatenate(Q);x0,y0=np.maximum(A.min(0)-30,0).astype(int);x1,y1=(A.max(0)+30).astype(int);x1=min(x1,787)
    J=np.minimum(I,190)[y0:y1,x0:x1].astype(np.float32);J=np.clip((J-np.percentile(J,1))/(np.percentile(J,97)-np.percentile(J,1))*235+10,0,255).astype(np.uint8);k=1000/J.shape[1];a=cv2.cvtColor(cv2.resize(J,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
    for n,(i,q) in enumerate(zip(d["keep"],Q)):
        q=(q-[x0,y0])*k;c=(150,150,150) if d["nm"][i]=="R20" else (40,140,255) if i in d["amb"] else (255,190,90) if d["known"][i] else (60,235,255);cv2.polylines(b,[q.round().astype(np.int32)],False,c,2,cv2.LINE_AA);m=q[int(len(q)*(.3+.2*(n%3)))].round().astype(int)
        for w,cc in((4,(0,0,0)),(1,c)):cv2.putText(b,d["nm"][i],(int(m[0])+5,int(m[1])),0,.6,cc,w,cv2.LINE_AA)
    o=np.hstack([a,b]);o=cv2.copyMakeBorder(o,34,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(o,f"frame {f}: raw                                                                              blue known   yellow new   orange one or two?   grey R20, open",(10,24),0,.65,(255,255,255),1,cv2.LINE_AA);R.append(o)
cv2.imwrite("nets/lashes_now.png",np.vstack(R))
