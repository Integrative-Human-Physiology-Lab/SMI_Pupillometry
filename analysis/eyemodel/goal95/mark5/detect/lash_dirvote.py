# the remotely trained finder (one output per direction, artificial pictures only) on every good real frame -> votes per opening, on the same yardstick as the ridge search. usage: lash_dirvote.py weights.pt
import sys,os,pickle;WT=sys.argv[1];ZZ=float(sys.argv[2])
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_pool.py").read().split('if __name__=="__main__":')[0];exec(s)
sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet");sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_gpu;mc2_gpu.acquire("lash finder");import torch,dirnet as dn
net=dn.Net(48).cuda();net.load_state_dict(torch.load(WT,map_location="cuda",weights_only=True));net.eval()
def warpM(h):
    X=np.concatenate(OUT[h]["X"]);Q=np.c_[A,np.ones(len(A))];w=np.ones(len(A))
    for _ in range(5):c=np.linalg.lstsq(Q*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-Q@c).T)/.7))
    M=c.T.astype(np.float64).copy();M[:,2]=c[:2].T@lo+c[2];return M
sh=[tuple(int(v) for v in np.random.default_rng(50+e).choice([-1,1],2)*np.random.default_rng(90+e).integers(6,46,2)) for e in range(ne)];PR=[]
with torch.no_grad():
    for h in HG:
        I=cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0);I=I[:,:787];ph,pw=(-I.shape[0])%8,(-I.shape[1])%8;J=cv2.resize(I,None,fx=ZZ,fy=ZZ,interpolation=cv2.INTER_AREA);x=torch.from_numpy(np.pad(J,((0,(-J.shape[0])%8),(0,(-J.shape[1])%8)),mode='edge')).cuda().float()[None,None]/255
        with torch.autocast("cuda",torch.float16):p=net(dn.norm(x)).float().sigmoid()[0].cpu().numpy();p=np.stack([cv2.resize(q[:J.shape[0],:J.shape[1]],(I.shape[1],I.shape[0]),interpolation=cv2.INTER_LINEAR) for q in p])
        M=warpM(h);PR.append(np.stack([cv2.warpAffine(q,M,(int(W),int(H)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP) for q in p]))
mc2_gpu.release();PR=np.stack(PR);print("network outputs",PR.shape,"share of points > .5 in the lash region %.3f"%(PR.max(1)[:,dkA<28]>.5).mean(),flush=True)
PR=np.roll(PR,NB//2,axis=1);PR=np.maximum(PR,np.maximum(np.roll(PR,1,1),np.roll(PR,-1,1)))   # to our bins (normal direction), neighbours in direction count
PR=np.stack([[cv2.dilate(q,K) for q in f] for f in PR])
def nv(eps,t,shift=None):
    V=np.zeros((NB,H,W),np.float32)
    for e in eps:
        v=((PR[ep==e]>t).mean(0)>=.5).astype(np.float32);V+=np.roll(v,shift[e],(1,2)) if shift is not None else v
    return V/len(eps)
res={}
for t in(.3,.5,.7):
    v1,v2,vn=nv(a,t),nv(b,t),nv(a,t,sh);res[t]=(yard(v1,v2,vn,"finder > %.1f, half 1"%t),yard(v2,v1,vn,"finder > %.1f, half 2"%t))
pickle.dump(dict(res=res,lo=lo,V={t:(nv(a,t)*len(a)+nv(b,t)*len(b))/ne for t in(.3,.5,.7)}),open("detect/lash_dirvote_%s.pkl"%sys.argv[2],"wb"));print("VOTED")
