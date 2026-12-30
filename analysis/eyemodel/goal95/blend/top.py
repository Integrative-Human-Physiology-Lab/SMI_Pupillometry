"""the lash line (top) in every frame of all clips, from Valentin's line on frame 0 of clip 2 (42609), right part only (picture crop starts at 900)"""
import sys,json,numpy as np,cv2;sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis");import lash_line as LL,lid_follow as LF
M="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/";q=LL.LashLine("D:/Komisaruk_Lab/Iris Study/WHISKERAS/gui_records_test2/BN_070622_LEFT_lid_clip2");p=np.array(q.P["top"][0])-[900,0];rd=lambda f:cv2.imread(f"{M}f/{f}.png",0)[:,:787];x=np.arange(2.,772,4);FR=json.load(open(M+"frames.json"))
ref=LF.reference(rd(42609),x,LL.curve(p,x));R={f:LF.find(ref,rd(f)) for _,f in FR};X=np.arange(787.);T={f:np.interp(X,x,y) for f,(y,m) in R.items()};np.savez("top.npz",f=[f for _,f in FR],top=np.array([T[f] for _,f in FR]),match=[R[f][1] for _,f in FR]);S=[]
for c in range(5):
    F=[f for k,f in FR if k==c];m=np.array([R[f][1] for f in F]);print("clip",c,"match",m.min().round(2),np.median(m).round(2),"biggest step px",np.abs(np.diff([T[f].mean() for f in F])).max().round());r=[]
    for f in [F[i] for i in np.linspace(0,len(F)-1,7).astype(int)]:
        b=cv2.cvtColor(np.clip(rd(f)*1.6,0,255).astype(np.uint8),8);cv2.polylines(b,[np.c_[X,T[f]].round().astype(np.int32)],False,(0,150,255),4);cv2.putText(b,f"{f} {R[f][1]:.2f}",(10,1040),0,1.6,(255,255,255),4);r.append(cv2.resize(b,(265,364),interpolation=cv2.INTER_AREA))
    S.append(np.hstack(r))
cv2.imwrite("top.png",np.vstack(S))
