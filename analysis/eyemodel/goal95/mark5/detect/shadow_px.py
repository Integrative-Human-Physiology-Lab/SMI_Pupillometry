# distance in full-picture px from the predicted shadow to the nearest streak centre (ridge maximum across the line within 14 px), height chosen on the other lid heights; same for wrong placements (any dense pattern gives some distance)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from gpu_means import *
OFF=torch.arange(-14,14.1,.5,device=dv)
def dist(s,i):   # s (B,24,2) full px -> signed offset to the strongest ridge, strength, valid
    t=torch.gradient(s,dim=1)[0];t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);nn=torch.stack([-t[...,1],t[...,0]],-1);nn=nn*torch.where(nn[...,:1]<0,-1.,1.);q=(s[:,:,None]+nn[:,:,None]*OFF[None,None,:,None])/2;g=torch.stack([q[...,0]/393*2-1,q[...,1]/539*2-1],-1);k=torch.nn.functional.grid_sample(K[i][None].expand(len(s),4,540,394),g,align_corners=True);tx,ty=t[...,0:1],t[...,1:2];v=10*(-(k[:,0]*ty**2+k[:,1]*tx**2-2*k[:,2]*tx*ty));v=torch.where(k[:,3]>.9,v,torch.full_like(v,-99.));a=(k[:,3]>.9).float().mean(-1)>.9
    # smooth along the line so that one streak is followed
    v=torch.nn.functional.avg_pool1d(v.permute(0,2,1),5,1,2,count_include_pad=False).permute(0,2,1);m,j=v[...,1:-1].max(-1);return OFF[j+1],m,a
R=[]
for k in("50006:14","50006:16","50006:15","50006:12","50006:18","50006:102","50006:8"):
    A=T(places(L.P[k])[::4]);Z=[score(x) for x in torch.split(A,24)];S,N=(torch.cat([z[i] for z in Z]).sum(1) for i in(0,1));X=torch.nan_to_num(A,nan=-999.);have=torch.isfinite(A).all(-1).all(-1);D=[];G=[];M=[]
    for i in range(n):
        j=[q for q in range(n) if q!=i];c=S[...,j].sum(-1)/torch.sqrt(N[...,j].sum(-1)+20);c=torch.where(N[...,j].sum(-1)<20,torch.full_like(c,-9e9),c);b=c.argmax(1);s=cast(lift(X[:,i],PR[b]),LP["near"])
        d=[];g=[];m=[]
        for x in torch.split(s,64):o=dist(x,i);d.append(o[0]);m.append(o[1]);g.append(o[2])
        D.append(torch.cat(d));M.append(torch.cat(m));G.append(torch.cat(g)&have[:,i][:,None])
    D,M,G=(torch.stack(x,1) for x in(D,M,G));w=(G&(M>.3)).float();c=w.sum((1,2));e=(D.abs()*w).sum((1,2))/c.clamp(min=1);cov=c/G.float().sum((1,2)).clamp(min=1);ok=G.float().sum((1,2))>=25;e,cov,ok=(x.cpu().numpy() for x in(e,cov,ok));W=ok.copy();W[0]=False;bias=float((D[0]*w[0]).sum()/w[0].sum().clamp(min=1));res=float(((D[0]-(D[0]*w[0]).sum(1,keepdim=True)/w[0].sum(1,keepdim=True).clamp(min=1)).abs()*w[0]).sum()/w[0].sum().clamp(min=1))
    if not ok[0]:print(k,"too few points");continue
    print("%s mean distance %.2f px (signed %+.2f), streak found at %.0f%% of points | wrong placements %.2f px at %.0f%%, share as near %.3f | per lid height signed"%(k,e[0],bias,100*cov[0],np.median(e[W]),100*np.median(cov[W]),((e[W]<=e[0])&(cov[W]>=cov[0])).mean()),[round(float((D[0,i]*w[0,i]).sum()/w[0,i].sum()),1) if w[0,i].sum()>3 else None for i in range(n)])
