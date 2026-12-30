# Valentin's cloud (#160): the WHOLE lash mask with its holes, moved / stretched / sheared / softened by one rule for all lid heights, against shadows A, B, C. no lash-to-shadow pairs. one lid height left out each time.
# controls through the same search: mirrored mask, mask slid far, masks of the wrong lid height. planted cloud in real texture first.
import sys,os,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];os.environ["AREA"]="3"
import lid_means_fit as L,numpy as np,cv2,torch,torch.nn.functional as F
sys.path.append("C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
try:
    import mc2_gpu;mc2_gpu.acquire("cloud")
except ImportError:mc2_gpu=None;print("GPU registry not importable, running on the CPU")
dv="cuda" if mc2_gpu else "cpu";n=len(L.FR);H,W=270,197;lid=np.array([float(L.LD[f]["lid"][500]) for f in L.FR]);tl=torch.tensor(lid-lid.mean(),device=dv,dtype=torch.float32);l4=torch.tensor(lid/4,device=dv,dtype=torch.float32)
T=[];O=[]
for i in range(n):o=L.OK[i].astype(np.float32);t=cv2.resize(np.nan_to_num(L.D[i])*o,(W,H),interpolation=cv2.INTER_AREA);o=cv2.resize(o,(W,H),interpolation=cv2.INTER_AREA);T.append(np.where(o>.5,t/np.maximum(o,.01),0));O.append(o>.5)
T=torch.tensor(np.array(T),device=dv).float();O=torch.tensor(np.array(O),device=dv).float()
K=torch.tensor(np.array([cv2.resize(cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787].astype(np.float32)/255,(W,H),interpolation=cv2.INTER_AREA) for f in L.FR]),device=dv).float()
yy,xx=torch.meshgrid(torch.arange(H,device=dv).float(),torch.arange(W,device=dv).float(),indexing="ij")
LOW=torch.tensor([-25,-5,-.4,-.4,.7,.5,-.6,.6,-.01],device=dv);HI=torch.tensor([25,55,.4,.4,1.5,1.8,.6,4.,.01],device=dv)   # quarter px: shift x, y; their change per lid px; stretch x, y; shear; softness and its change
def g1(x,s):   # softness per picture
    r=torch.arange(-12,13,device=dv).float();k=torch.exp(-.5*(r/s[:,None])**2);k=k/k.sum(1,keepdim=True);B=x.shape[0];x=x[None];x=F.conv2d(x,k[:,None,None],padding=(0,12),groups=B);return F.conv2d(x,k[:,None,:,None],padding=(12,0),groups=B)[0]
def model(p,K_):   # p P,9 -> P,n,H,W
    P=len(p);d=tl[None]/4;sx=p[:,0:1]+p[:,2:3]*d;sy=p[:,1:2]+p[:,3:4]*d;X=xx[None,None]-sx[...,None,None]-W/2;Y=yy[None,None]-sy[...,None,None]-l4[None,:,None,None];b=Y/p[:,5,None,None,None];a=(X-p[:,6,None,None,None]*Y)/p[:,4,None,None,None];g=torch.stack([(a+W/2)/(W-1)*2-1,(b+l4[None,:,None,None])/(H-1)*2-1],-1).view(P*n,H,W,2)
    m=F.grid_sample(K_[None].expand(P,-1,-1,-1).reshape(P*n,1,H,W),g,align_corners=True)[:,0];s=(p[:,7:8]+p[:,8:9]*tl[None]).clamp(.5,5).reshape(-1);m=g1(m,s);return (m-g1(m,torch.full((P*n,),4.,device=dv))).view(P,n,H,W)
def sums(p,K_,Y_):
    r=[]
    for q in p.split(48):
        m=model(q,K_)*O;c=O.sum((1,2));mu=m.sum((2,3))/c;my=(Y_*O).sum((1,2))/c;m=(m-mu[...,None,None])*O;y=(Y_-my[:,None,None])*O;r.append(torch.stack([(m*y).sum((2,3)),(m*m).sum((2,3)),(y*y).sum((1,2))[None].expand(len(q),-1)],-1))
    return torch.cat(r)
G=torch.Generator(device=dv)
def fit(K_,Y_,N=5000,seed=1):
    G.manual_seed(seed);p=LOW+(HI-LOW)*torch.rand(N,9,generator=G,device=dv);S=sums(p,K_,Y_)
    c=lambda s:s[...,0].sum(1)/(s[...,1].sum(1)*s[...,2].sum(1)).clamp(min=1e-9).sqrt();num=den=yy2=0.;ins=[]
    for i in range(n):
        k=[j for j in range(n) if j!=i];q=p[c(S[:,k]).topk(24).indices]
        for w in(.12,.05,.02):
            z=(q[:,None]+(HI-LOW)*w*torch.randn(len(q),20,9,generator=G,device=dv)).reshape(-1,9).clamp(LOW,HI);z=torch.cat([q,z]);s=sums(z,K_,Y_);o=c(s[:,k]).topk(24).indices;q=z[o];best=s[o[0]];pb=q[0]
        num+=best[i,0]/best[k,1].sum().sqrt()*1;den+=best[i,1]/best[k,1].sum();yy2+=best[i,2];ins.append(c(best[None][:,k])[0].item())
    return (num/(den*yy2).sqrt()).item(),np.mean(ins),pb.cpu().numpy()
roll=lambda d:torch.roll(K,d//4,2);C={"mirrored":K.flip(2),"wrong lid height":K[torch.arange(n-1,-1,-1)]};C.update({"slid %d px"%d:roll(d) for d in(-320,-240,-160,160,240,320)});C["mirrored, slid 160"]=torch.roll(K.flip(2),40,2);C["mirrored, slid -160"]=torch.roll(K.flip(2),-40,2)
pt=torch.tensor([[6,20,.05,.15,1.05,1.1,.15,1.8,0.]],device=dv);A=model(pt,K)[0];sd=lambda t:((t*t*O).sum()/O.sum()).sqrt();tex=torch.roll(T.flip(2),17,2)*torch.roll(O.flip(2),17,2);tex=tex/sd(tex)
CS={"PLANT 30 %":A/sd(A)*.55+tex*.84,"PLANT 10 %":A/sd(A)*.32+tex*.95,"no cloud, only texture":tex,"REAL":T};R={}
for nme,Y_ in CS.items():
    r=fit(K,Y_);R[nme]={"true":r};w=[]
    for cn,Kc in C.items():q=fit(Kc,Y_);R[nme][cn]=q;w.append((q[0],cn))
    w.sort(reverse=True);print("%-24s unseen lid heights %.3f (in the fit %.3f) | controls best %.3f (%s), median %.3f | as good %d of %d | %s"%(nme,r[0],r[1],w[0][0],w[0][1],np.median([a for a,_ in w]),sum(a>=r[0] for a,_ in w),len(w),np.round(r[2],2)),flush=True);pickle.dump(R,open("detect/cloud.pkl","wb"))
if mc2_gpu:mc2_gpu.release()
print("CLOUDDONE")
