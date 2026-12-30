# averages per lid height, all fresh frames, iris (from each frame's pupil) cut out frame by frame; two versions: before and after the 56000 mark, for testing on separate times. several cores
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import cv2,numpy as np,pickle;from collections import defaultdict;from multiprocessing import Pool
ZP=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"]
def one(a):
    f,items,l=a;cv2.setNumThreads(1);T=np.minimum(cv2.imread(f"f/{f}.png",0)[:,:787],190).astype(np.float32);S=[];yy,xx=np.mgrid[:1080,:787]
    for d,h,M,_ in items:
        I=np.minimum(cv2.imread(f"{d}/{h}.png",0),190).astype(np.float32);p=ZP[h];w=cv2.warpAffine(I,M,(787,1080),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderValue=0);w*=np.median(T[400:700,300:700])/max(np.median(w[400:700,300:700]),1);k=cv2.warpAffine((np.hypot(xx+900-p[0],yy-p[1])>425).astype(np.uint8),M,(787,1080),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP);w[(k==0)|(w<1)]=np.nan;S.append(w.astype(np.float16))
    S=np.stack(S);h=np.array([x[1] for x in items]);o={}
    for nm,g in(("mean",h>0),("a",h<56000),("b",h>=56000)):
        if g.sum()>=4:
            c=np.isfinite(S[g]).sum(0);m=np.nanmedian(S[g].astype(np.float32),0);m[c<max(4,.3*g.sum())]=np.nan;o[nm]=m
    o.update(n=len(h),na=int((h<56000).sum()),nb=int((h>=56000).sum()),mom=len({x//60 for x in h}),lid=l);return f,o
if __name__=="__main__":
    LD=pickle.load(open("detect/layer_data.pkl","rb"));G=defaultdict(list)
    for d in("fresh","fresh2"):
        for h,q in pickle.load(open(f"detect/{d}.pkl","rb")).items():
            if q["cc"]>=.68:G[q["f"]].append((d,h,q["M"],q["cc"]))
    J=[(f,sorted(v,key=lambda x:-x[3])[:120],LD[f]["lid"]) for f,v in G.items() if len(v)>=6]
    with Pool(5) as p:O=dict(p.imap_unordered(one,J))
    F=sorted(O,key=lambda f:O[f]["lid"][500]);im=[]
    hp=lambda x:(lambda x:cv2.GaussianBlur(x,(0,0),2)-cv2.GaussianBlur(x,(0,0),14))(np.nan_to_num(x,nan=100).astype(np.float32));yy,xx=np.mgrid[:1080,:787]
    for f in F:
        o=O[f];l=o["lid"];r=np.nan
        if "a" in o and "b" in o:z=(yy>l[None]+110)&(yy<l[None]+210)&(xx>280)&(xx<640)&cv2.erode((np.isfinite(o["a"])&np.isfinite(o["b"])).astype(np.uint8),np.ones((31,31)))>0;r=np.corrcoef(hp(o["a"])[z],hp(o["b"])[z])[0,1] if z.sum()>500 else np.nan
        print(f,"lid %.0f"%l[500],"early",o["na"],"late",o["nb"],"moments",o["mom"],"| streak region early against late r %.2f"%r)
        for nm in("a","b"):
            m=o.get(nm);y=int(l[380])-10;v=cv2.createCLAHE(3,(6,6)).apply(np.nan_to_num(m).clip(0,255).astype(np.uint8))[y:y+260,200:640].copy() if m is not None else np.zeros((260,440),np.uint8);cv2.putText(v,f"{f} {'early' if nm=='a' else 'late'} {o['n'+nm]}",(6,20),0,.55,255,1,16);im.append(v)
    pickle.dump(O,open("detect/lid_means2.pkl","wb"));im+=[np.zeros_like(im[0])]*(-len(im)%4);cv2.imwrite("nets/lid_means2.png",np.vstack([np.hstack(im[i:i+4]) for i in range(0,len(im),4)]))
