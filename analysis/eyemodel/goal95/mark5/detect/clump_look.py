exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read())
print("lash lines known:",len(L.P),{k:sum(q is not None for q in v) for k,v in L.P.items()})
o=[]
C_=(np.array([[230,184,0],[86,180,233],[47,191,143],[255,127,80],[204,121,167],[181,230,85],[143,155,255],[255,179,198],[0,213,213],[208,139,69],[201,160,255],[255,224,138],[127,208,127],[255,107,138]])[:,::-1])
for i in(2,5):
    Mi=np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8);g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(Mi),cv2.COLOR_GRAY2BGR);S=2;x0,x1,y0,y1=190,787,420,760;a=cv2.resize(g[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC);b=a.copy()
    p,dd,w,gg,sd=D14[i];p=p.cpu().numpy();w=w.cpu().numpy();gg=gg.cpu().numpy()
    lay=np.zeros((1080,787,3),np.float32);al=np.zeros((1080,787),np.float32)
    for (x,y),ww,q in zip(p,w,gg):
        x,y=int(x),int(y);lay[y:y+2,x:x+2]=C_[int(q)%14];al[y:y+2,x:x+2]=min(1,ww*2.5)
    la=cv2.resize(lay[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST);aa=cv2.resize(al[y0:y1,x0:x1],None,fx=S,fy=S)[...,None]*.6;b=(b*(1-aa)+la*aa).astype(np.uint8)
    for q in range(G14):
        k=(gg==q)&(w>.2)
        if k.any():m=np.median(p[k],0);cv2.putText(b,str(q+1),(int((m[0]-x0)*S)-8,int((m[1]-y0)*S)+8),0,.8,(255,255,255),2)
    c=a.copy();rg=np.random.default_rng(1)
    for k,v in L.P.items():
        if v[i] is not None:cv2.polylines(c,[((v[i]-[x0,y0])*S).round().astype(np.int32)],False,tuple(int(t) for t in rg.integers(90,255,3)),2,cv2.LINE_AA)
    o.append(np.vstack([b,c]))
cv2.imwrite("nets/clump_look.png",np.hstack(o))
