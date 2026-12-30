# do the lashes THEMSELVES move in the picture like the streaks? same table, on the lash layer (net x darkness), blurred like out-of-focus lashes
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/part_moves.py").read();exec(src[:src.index("T0=table(SD)")])
W0=torch.stack([torch.as_tensor(cv2.resize((cv2.GaussianBlur(cv2.imread(f"v/lashnet2/{L.FR[i]}.png",0)[:,:787].astype(np.float32)/255,(0,0),6.)),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use])
W0=(blur(W0[:,None],1.2)-blur(W0[:,None],4.3))[:,0];yy=torch.arange(HH,device=dv)[None,:,None]*4.;xx=torch.arange(WW,device=dv)*4
M=torch.stack([((yy[0]>T(np.interp(np.arange(WW)*4,np.arange(787),L.lid[i]))[None]+10)&(yy[0]<T(np.interp(np.arange(WW)*4,np.arange(787),L.lid[i]))[None]+230)&(xx[None]>210)&(xx[None]<770)).float() for i in use])
Y=torch.stack([(W0[n]-(W0[n]*M[n]).sum()/M[n].sum())*M[n] for n in range(8)]);T0=table(SD)
for n,(a,b) in enumerate(XB+[(100,787)]):
    s,c=T0[n];o=np.argsort(-s)[:3];print("LASHES x %3d-%3d: "%(a,b)+" | ".join("(%.2f, %.2f) %.2f"%(*V[k],s[k]) for k in o)+" | (.25,.75) %.2f (0,1) %.2f stays %.2f"%(s[V.index((.25,.75))],s[V.index((0.,1.))],s[V.index((0.,0.))]))
