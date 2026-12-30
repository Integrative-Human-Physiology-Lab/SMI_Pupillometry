from com import *
import torch,torchvision,time
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2");import mc2_gpu as gp
HPS=[np.stack([hp(im) for im in raw(c)]) for c in range(5)];np.savez("hp.npz",**{str(c):h.astype(np.float16) for c,h in enumerate(HPS)})
grid=np.stack(np.meshgrid(GX,GX),-1).reshape(-1,2).astype(np.float32);K=len(GX);out={}
def tog(F):return cv2.blur(F,(9,9))[np.ix_(GX,GX)]
def dis(a,b,init=None):
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setPatchSize(16);d.setPatchStride(4);d.setFinestScale(1);d.setVariationalRefinementIterations(10);return d.calc(a,b,init)
def block(A,B):  # 96 px windows, search +-80 px at 1/4, then fine
    a,b=[cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for x in(A,B)];b2=cv2.copyMakeBorder(b,32,32,32,32,cv2.BORDER_CONSTANT,value=0);a2=cv2.copyMakeBorder(a,12,12,12,12,cv2.BORDER_CONSTANT,value=0);F=np.zeros((K,K,2),np.float32)
    for i,y in enumerate(GX):
        for j,x in enumerate(GX):
            u,v=int(x//4),int(y//4);t=a2[v:v+25,u:u+25];s=b2[v:v+64+1,u:u+64+1];r=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED);yy,xx=np.unravel_index(r.argmax(),r.shape);F[i,j]=4*(xx-20),4*(yy-20)
    return F
sf=cv2.SIFT_create(4000,contrastThreshold=.01);bf=cv2.BFMatcher()
def aff(a,b):
    ka,da=sf.detectAndCompute(a,None);kb,db=sf.detectAndCompute(b,None);m=[p for p,q in bf.knnMatch(da,db,k=2) if p.distance<.75*q.distance] if da is not None and db is not None else []
    if len(m)<20:return np.zeros((K,K,2),np.float32)
    A,k=cv2.estimateAffine2D(np.float32([ka[x.queryIdx].pt for x in m]),np.float32([kb[x.trainIdx].pt for x in m]),ransacReprojThreshold=3)
    return ((grid@A[:,:2].T+A[:,2])-grid).reshape(K,K,2).astype(np.float32) if A is not None else np.zeros((K,K,2),np.float32)
t=time.time()
for c,H in enumerate(HPS):
    for d in(1,-1):
        for i in range(len(H)):
            j=i+d
            if not 0<=j<len(H):continue
            a,b=u8(H[i]),u8(H[j]);out.setdefault(("aff",c,d),[]).append(aff(a,b));B=block(H[i],H[j]);out.setdefault(("block",c,d),[]).append(B);M=np.dstack([cv2.medianBlur(B[...,k],5) for k in(0,1)]);init=cv2.resize(M,(N,N));out.setdefault(("dis",c,d),[]).append(tog(dis(a,b)));out.setdefault(("disb",c,d),[]).append(tog(dis(a,b,init.copy())))
    print("clip",c+1,round(time.time()-t),flush=True)
gp.acquire("lash track raft")
m=torchvision.models.optical_flow.raft_large(weights="C_T_SKHT_V2").cuda().eval()
with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
    for c,H in enumerate(HPS):
        T=torch.from_numpy(np.stack([u8(h) for h in H]))[:,None].repeat(1,3,1,1).float()/127.5-1
        for d in(1,-1):
            for i in range(len(H)):
                j=i+d
                if 0<=j<len(H):out.setdefault(("raft",c,d),[]).append(tog(m(T[i:i+1].cuda(),T[j:j+1].cuda(),num_flow_updates=20)[-1][0].float().permute(1,2,0).cpu().numpy()))
gp.release()
import pickle;pickle.dump(out,open("fields.pkl","wb"));print("done",round(time.time()-t))
