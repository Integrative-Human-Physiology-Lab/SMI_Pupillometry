# does the 7-frame finder tell lash from shadow on the REAL video? the 22 confirmed lashes of clip 1 against Valentin's confirmed shadows A, B, C (same frames). against: same training with one frame, and the two finders in use. finder pictures at size .6
sys_auc=0
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
import sys;sys.path.insert(0,LD.CODE+"quill");from rule import auc
import sys,json,pickle,numpy as np,cv2
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2");sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet")
import mc2_gpu;mc2_gpu.acquire("clip finder on real frames");import torch,clipnet as c,dirnet as dn
from scipy.ndimage import map_coordinates as mc
W="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/";X=[np.asarray(x,float) for x in pickle.load(open("detect/strand_em.pkl","rb"))["clip"]["X"]];F=[int(f) for f in pickle.load(open("detect/strand_all.pkl","rb"))["G0"]["F"]];AB=json.load(open("detect/abc_lines.json"));SH={k:np.array(p,float)+[{"A":6,"B":-8,"C":-5}[k],0] for k,p in AB.items()}
def rs(x,n=2.):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def samp(M,l,w=4):l=rs(l);d=np.gradient(l,axis=0);d/=np.hypot(*d.T)[:,None]+1e-9;n=np.c_[-d[:,1],d[:,0]];o=np.arange(-w,w+.1,1);return mc(M,[l[:,1,None]+o*n[:,1:],l[:,0,None]+o*n[:,:1]],order=1).max(1)
P={f:cv2.resize(cv2.imread(f"f/{f}.png",0),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA) for f in F};h,w=P[F[0]].shape;h-=h%8;w-=w%8;x={f:c.norm(torch.from_numpy(P[f][:h,:w]).cuda().float()[None,None]/255)[0,0] for f in F}
up=lambda q:cv2.resize(q.float().cpu().numpy(),None,fx=1/.6,fy=1/.6,interpolation=cv2.INTER_LINEAR)
def net(kind):
    if not kind.endswith(".pt"):n=c.ClipNet().cuda();n.load_state_dict(torch.load(W+("kaggle_clip_out/clip_%s.pt"%kind[:2] if kind in("t7","t1","t7 one frame") else kind+".pt"),map_location="cuda",weights_only=True))
    else:n=dn.Net(48).cuda();n.load_state_dict(torch.load(W+kind,map_location="cuda",weights_only=True))
    return n.eval()
res={}
with torch.no_grad():
    for k in (sys.argv[1:] or ("t7","t7 one frame","t1","dirnet_60.pt","dirnet3_final.pt")):
        n=net(k);VL=[];VS={s:[] for s in SH};L=[];S={s:[] for s in SH};LS=[];SS={s:[] for s in SH}
        for i in range(3,len(F)-3):
            f=F[i];I=torch.stack([x[F[i+d]] if k=="t7" else x[f] for d in range(-3,4)])[None] if not k.endswith(".pt") else x[f][None,None]
            with torch.autocast("cuda",torch.float16):p=n(I)[0]
            p=p.float().sigmoid();m=up(p[:12].amax(0));q=up(p[12]) if len(p)>12 else None;VL+=[samp(m,a[i]) for a in X];[VS[s].append(samp(m,SH[s])) for s in SH];[S[s].append((samp(m,SH[s])>.5).mean()) for s in SH]
            if q is not None:LS.append([(samp(q,a[i])>.5).mean() for a in X]);[SS[s].append((samp(q,SH[s])>.5).mean()) for s in SH]
        a_=np.concatenate(VL);b_={s:np.concatenate(VS[s]) for s in SH};print("%-16s"%k," | ".join("lashes %.2f found: A %.2f B %.2f C %.2f"%(c_,*[(b_[s]>np.quantile(a_,1-c_)).mean() for s in SH]) for c_ in(.5,.7,.8,.9)),"| lash against shadow (.5 = guessing) %.3f"%auc(a_,np.concatenate(list(b_.values()))),flush=True)
mc2_gpu.release();print("CLIPREALDONE")
