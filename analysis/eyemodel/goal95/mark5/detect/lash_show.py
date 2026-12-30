# picture for Valentin: unseen frames; every line is PREDICTED (depth and shape from other openings, turn from the other lashes, place after the blink from other frames of the same opening), never drawn on that frame's own lash
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_noise.py").read().split("sh=np.array([k for k")[0])
import cv2
D_=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D_["OUT"];Cc=g["C"];kk=g["kk"];cl=cv2.createCLAHE(3,(6,6));err=np.abs(E-A).mean((1,2));cand=[k for k in big];cand=[k for k in cand if min(OUT[h]["corr"] for h in H[ep==k])>=.7][:];sel=[]
for k in cand:   # the MIDDLE frame of each opening, not the best one
    j=np.nonzero(ep==k)[0];sel.append(j[len(j)//2])
sel=[sel[i] for i in np.linspace(0,len(sel)-1,3).round().astype(int)];rows=[];Z=2.2
for t in sel:
    h=H[t];I=cl.apply(cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0));X=OUT[h]["X"];P=np.concatenate(X);x0=int(max(P[:,0].min()-25,0));y0=int(max(P[:,1].min()-30,0));W_,H_=420,260;base=cv2.cvtColor(cv2.resize(I[y0:y0+H_,x0:x0+W_],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);pan=[base.copy()]
    for e_ in(E[t],E[t]-A[t]):
        q=base.copy()
        for i in range(L):
            x=X[i];n=np.gradient(x,axis=0);n/=np.maximum(np.hypot(*n.T),1e-6)[:,None];n=np.c_[-n[:,1],n[:,0]];d=np.interp(np.arange(len(x)),kk[i],e_[i]);m=np.abs(e_[i]).mean();col=(60,230,60) if m<.5 else(0,215,255) if m<1 else(50,50,255);cv2.polylines(q,[((x-d[:,None]*n-[x0,y0])*Z*8).round().astype(np.int32)],False,col,1,cv2.LINE_AA,3)
        pan.append(q)
    T_=["unseen frame %d, video only"%h,"one fixed 3D fan: %.2f px off on average"%np.abs(E[t]).mean(),"3D fan + small move per blink: %.2f px off"%np.abs(E[t]-A[t]).mean()]
    for q,s in zip(pan,T_):cv2.rectangle(q,(0,0),(q.shape[1],26),(0,0,0),-1);cv2.putText(q,s,(8,19),0,.58,(255,255,255),1,cv2.LINE_AA)
    w=min(x.shape[1] for x in pan);rows.append(np.hstack([x for x in pan]));print(h,"opening of",(ep==ep[t]).sum(),"frames",T_[1:])
w=max(r.shape[1] for r in rows);rows=[cv2.copyMakeBorder(r,0,6,0,w-r.shape[1],cv2.BORDER_CONSTANT) for r in rows];leg=np.zeros((34,w,3),np.uint8);cv2.putText(leg,"Lines are predictions, not traced on this frame.  Green: under .5 px off   Yellow: .5 to 1 px   Red: over 1 px",(8,23),0,.62,(255,255,255),1,cv2.LINE_AA);cv2.imwrite("nets/results_lashes_1229.png",np.vstack([leg]+rows))
