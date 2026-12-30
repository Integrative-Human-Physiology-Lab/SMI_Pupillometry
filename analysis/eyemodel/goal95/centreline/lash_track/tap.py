# usage: tap.py cot|boot  (runs in that tool's own venv)
from com import *
import torch,time,pickle
H=np.load("hp.npz");w=sys.argv[1];out={};g=np.stack(np.meshgrid(GX[::2],GX[::2]),-1).reshape(-1,2).astype(np.float32)
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2");import mc2_gpu as gp;gp.acquire("lash track "+w);torch.set_grad_enabled(False)
if w=="cot":
    sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code");import run_cotracker as RC;RC.RES=(512,512);m=RC.load_model();f=lambda V,Q:RC.run(m,V,Q)[:2]
else:
    sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/TOOLS/tapnet/src");from tapnet.torch import tapir_model;m=tapir_model.TAPIR(pyramid_level=1);m.load_state_dict(torch.load("D:/Komisaruk_Lab/Iris Study/TOOLS/tapnet/checkpoints/bootstapir_checkpoint_v2.pt",map_location="cpu"));m=m.cuda().eval();R=256
    def f(V,Q):
        v=np.stack([cv2.resize(x,(R,R),interpolation=cv2.INTER_AREA) for x in V]);v=torch.from_numpy(np.repeat(v[...,None],3,-1)).float().cuda()/255*2-1;q=torch.from_numpy(np.c_[Q[:,0],Q[:,2]*R/N,Q[:,1]*R/N]).float().cuda();o=m(v[None],q[None]);vis=((1-torch.sigmoid(o["occlusion"][0]))*(1-torch.sigmoid(o["expected_dist"][0]))).cpu().numpy();return np.transpose(o["tracks"][0].cpu().numpy()*N/R,(1,0,2)),vis.T
t=time.time()
for c in range(5):
    V=np.stack([u8(h.astype(np.float32)) for h in H[str(c)]]);T=len(V)
    for s in range(0,T,6):   # queries every 6 frames, window +-9 frames
        a,b=max(0,s-9),min(T,s+10);Q=np.c_[np.full(len(g),s-a),g].astype(np.float32);tr,vi=f(V[a:b],Q);out[(c,s)]=(a,tr.astype(np.float32),vi.astype(np.float32))
    print(w,"clip",c+1,round(time.time()-t),flush=True)
pickle.dump(out,open(f"tap_{w}.pkl","wb"));gp.release()
