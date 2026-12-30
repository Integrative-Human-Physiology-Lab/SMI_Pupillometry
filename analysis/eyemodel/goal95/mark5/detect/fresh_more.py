# fresh half-closed frames after clip 1 (file 2 starts at 49380): crop, register the lash band to clip 1 (translation by template, then affine ECC), dark contrast D -> detect/fresh2.pkl
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import cv2,numpy as np,pickle,os,time;cv2.setNumThreads(2)
z=np.load("../../../fullrec/frames.npz",allow_pickle=True);p,o=z["pupil_full"],z["openness"];n=np.arange(56000,73400);k=(o[n]>.3)&(o[n]<.87)&(p[n,0]<900);W=set(n[k].tolist())|{50040};os.makedirs("fresh2",exist_ok=True)
if len(os.listdir("fresh2"))<len(W):
    c=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622_V0215_20780207_165810_1.mp4");i=49380
    while i<=max(W):
        if not c.grab():break
        if i in W:cv2.imwrite(f"fresh2/{i}.png",cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2GRAY)[:,900:1687])
        i+=1
a,b=cv2.imread("fresh2/50040.png",0).astype(int),cv2.imread("f/50040.png",0)[:,:787].astype(int);print("frame number check, 50040 against clip 1's file: mean difference",abs(a-b).mean())
def dark(I):
    b=cv2.dilate((I>175).astype(np.uint8),np.ones((7,7),np.uint8))>0;g=np.log(cv2.medianBlur(I,3).astype(np.float32)+4);w=(~b).astype(np.float32);a=np.where(b,0,g);B=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);return np.clip(np.where(b,0,100*(B(16)-B(2))),-10,10),b
if __name__=="__main__" and sys.argv[1]!="cut":
    LD=pickle.load(open("detect/layer_data.pkl","rb"));C=[f for f in range(49993,50050) if LD.get(f) is not None];d0=dark(cv2.imread("f/50040.png",0)[:,:787])[0][::2,::2];q=LD[50040];print("my D against the old D: r %.3f"%np.corrcoef(d0[q["ok"]],q["D"][q["ok"]].astype(float))[0,1])
    hp=lambda I:(lambda g:np.clip((g-cv2.GaussianBlur(g,(0,0),14))/(np.sqrt(cv2.GaussianBlur((g-cv2.GaussianBlur(g,(0,0),14))**2,(0,0),20))+4),-3,3))(np.minimum(I,190).astype(np.float32))
    R=[];y=[LD[f]["lid"][500] for f in C];S=sorted(C,key=lambda f:LD[f]["lid"][500]);S=[S[i] for i in np.linspace(0,len(S)-1,9).astype(int)]
    for f in S:l=int(np.min(LD[f]["lid"][300:]));y0,y1=max(l-40,0),int(np.max(LD[f]["lid"][300:]))+90;R.append((f,y0,y1,hp(cv2.imread(f"f/{f}.png",0)[:,:787])))
    O={};t=time.time()
    for h in sorted(W)[int(sys.argv[1])::6]:
        if h==50040 or not os.path.exists(f"fresh2/{h}.png"):continue
        I=cv2.imread(f"fresh2/{h}.png",0);J=hp(I);best=None
        for f,y0,y1,T in R:
            m=cv2.matchTemplate(J,T[y0:y1,330:750],cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(m)
            if best is None or v>best[0]:best=(v,f,y0,y1,T,l[0]-330,l[1]-y0)
        v,f,y0,y1,T,dx,dy=best;M=np.array([[1,0,dx],[0,1,dy]],np.float32);mask=np.zeros(T.shape,np.uint8);mask[y0:y1,300:780]=255
        try:cc,M=cv2.findTransformECC(T,J,M,cv2.MOTION_AFFINE,(3,60,1e-5),mask,5)
        except cv2.error:cc=0
        if cc>.6:D,b=dark(I);O[h]=dict(f=f,M=M,cc=cc,D=D[::2,::2].astype(np.float32),b=b[::2,::2],dy=dy)
    cc=np.array([x["cc"] for x in O.values()]);print(len(W)-1,"frames,",len(O),"registered; correlation 10/50/90 %%: %s"%np.percentile(cc,[10,50,90]).round(2),"%.0f s"%(time.time()-t));pickle.dump(O,open(f"detect/fresh2_{sys.argv[1]}.pkl","wb"))
