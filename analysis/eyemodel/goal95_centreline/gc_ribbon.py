"""Joint 2D ribbon fit = the fitted blurred-bar cross-section of the measured camera model, for ALL traced curves of an image at once, so that
crossings and close neighbours are explained by their own curves. Image model: I = enc( B * prod_c T_c + l (1 - prod_c T_c) ),
T_c = 1 - a(t) [Phi((d + W/2)/s) - Phi((d - W/2)/s)] * end caps; d = perpendicular distance to curve c; W = ws(t) * 0.09 * F / z,
s^2 = 1.06^2 + (defocus sigma at z)^2 with focus 81.7 mm, aperture 0.5 mm; B = cubic spline field (knots KB px: cannot form a lash).
Free per curve: perpendicular offsets at 5 px knots (bending penalty), darkness at 10 px knots, depth z (prior 66 +- 4 mm), width scale root / tip.
A centreline is a 2D measurement of ONE image; no 3D model enters."""
import math, numpy as np, torch
F_=4764.; FOC,AP,PSF=81.7,0.5,1.06; BLACK,SPAN,GAM=14.,241.,.45
dec=lambda g:((g-BLACK)/SPAN).clamp(min=1e-4)**(1/GAM); enc=lambda y:BLACK+SPAN*y.clamp(min=1e-6)**GAM
Phi=lambda x:0.5*(1+torch.erf(x/math.sqrt(2)))
def defoc(z):                                             # same formula as mc2_render.defocus_sigma (checked in gc_trace self-test)
    import mc2_render as RD; return RD.defocus_sigma(z,FOC,AP,F_)
def hat(n,step,dev):
    m=max(2,int(math.ceil((n-1)/step))+1); x=torch.linspace(0,m-1,n,device=dev); i=x.floor().long().clamp(max=m-2); f=x-i; f=f*f*(3-2*f) if step>7 else f
    B=torch.zeros(n,m,device=dev); r=torch.arange(n,device=dev); B[r,i]=1-f; B[r,i+1]+=f; return B
def crm(n,step,dev):                                      # Catmull-Rom interpolation matrix, knots every ~step px
    m=max(2,int(round((n-1)/step))+1); x=torch.linspace(0,m-1,n,device=dev); i=x.floor().long().clamp(max=m-2); f=x-i; r=torch.arange(n,device=dev); B=torch.zeros(n,m,device=dev)
    w=[-.5*f**3+f*f-.5*f,1.5*f**3-2.5*f*f+1,-1.5*f**3+2*f*f+.5*f,.5*f**3-.5*f*f]
    for k in range(4): B.index_put_((r,(i+k-1).clamp(0,m-1)),w[k],accumulate=True)
    return B
class Field(torch.nn.Module):
    def __init__(s,I,M,KB):
        super().__init__(); H,W=I.shape; dev=I.device; s.By,s.Bx=[Field.bs(n,KB,dev) for n in (H,W)]
        s.c=torch.nn.Parameter(torch.zeros(s.By.shape[1],s.Bx.shape[1],device=dev)); L=torch.log(dec(I)); w=M+1e-3
        # start: local upper envelope (mean + 0.7 sd) of the log image
        num=torch.einsum("ya,yx,xb->ab",s.By,L*w,s.Bx); de=torch.einsum("ya,yx,xb->ab",s.By,w,s.Bx); mu=num/de.clamp(min=1e-6); v=torch.einsum("ya,yx,xb->ab",s.By,L*L*w,s.Bx)/de.clamp(min=1e-6)-mu**2; s.c.data=(mu+.7*v.clamp(min=0).sqrt()).detach()
    @staticmethod
    def bs(n,K,dev):
        m=(n-1)//K+4; x=torch.arange(n,device=dev,dtype=torch.float32)/K; i=x.floor().long(); f=x-i; B=torch.zeros(n,m,device=dev); r=torch.arange(n,device=dev)
        for k,w in enumerate([(1-f)**3/6,(3*f**3-6*f**2+4)/6,(-3*f**3+3*f**2+3*f+1)/6,f**3/6]): B[r,i+k]=w
        return B
    def forward(s): return torch.exp(torch.einsum("ya,ab,xb->yx",s.By,s.c,s.Bx))
    def pen(s): c=s.c; return ((c[2:]-2*c[1:-1]+c[:-2])**2).sum()+((c[:,2:]-2*c[:,1:-1]+c[:,:-2])**2).sum()
def fit(I,M,curves,KB=28,its=400,sig=1.5,R=14,bend=100.,off_sd=3.,bgw=2.,l_grey=8.,verbose=False,init=None):
    """I (H,W) grey tensor, M mask, curves = list of (n,2) polylines at 1 px. Returns refined polylines, per-point darkness (grey contrast), params, model"""
    dev=I.device; H,W=I.shape; n=[len(c) for c in curves]; N=len(curves); off=np.r_[0,np.cumsum(n)]; Q0=torch.as_tensor(np.concatenate(curves),device=dev,dtype=torch.float32); cid=torch.repeat_interleave(torch.arange(N,device=dev),torch.as_tensor(n,device=dev))
    first=torch.zeros(len(Q0),dtype=torch.bool,device=dev); first[off[:-1]]=True; last=torch.zeros_like(first); last[off[1:]-1]=True
    nx=torch.where(last,torch.arange(len(Q0),device=dev),torch.arange(len(Q0),device=dev)+1); pv=torch.where(first,torch.arange(len(Q0),device=dev),torch.arange(len(Q0),device=dev)-1)
    tt=torch.cat([torch.linspace(0,1,k,device=dev) for k in n]); sm=lambda T:Q0.new_tensor(0)
    # smoothed tangents of the start curves (fixed normals)
    T0=Q0[nx]-Q0[pv]
    for _ in range(6): T0=.25*T0[nx]+.5*T0+.25*T0[pv]
    T0=T0/T0.norm(dim=1,keepdim=True).clamp(min=1e-6); N0=torch.stack([-T0[:,1],T0[:,0]],1)
    def sparse(fn,step):
        r,c,v,o=[],[],[],0
        for i,k in enumerate(n): B=fn(k,step,"cpu"); a=B.nonzero(); r.append(a[:,0]+int(off[i])); c.append(a[:,1]+o); v.append(B[a[:,0],a[:,1]]); o+=B.shape[1]
        return torch.sparse_coo_tensor(torch.stack([torch.cat(r),torch.cat(c)]),torch.cat(v),(len(Q0),o)).coalesce().to(dev),o
    So,mo=sparse(crm,5.); Sa,ma=sparse(hat,10.)
    o=torch.zeros(mo,1,device=dev,requires_grad=True); la=torch.full((ma,1),-1.5,device=dev,requires_grad=True); z=torch.zeros(N,device=dev,requires_grad=True); lw=torch.zeros(N,2,device=dev,requires_grad=True); lw.data[:,1]=-.4
    if init is not None:
        for p_,q_ in zip((la,z,lw),init): p_.data=q_.clone()
    bg=Field(I,M,KB); opt=torch.optim.Adam([dict(params=[o],lr=.05),dict(params=[la],lr=.05),dict(params=[z,lw],lr=.03),dict(params=bg.parameters(),lr=.01)]); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1. if i<its*.6 else .25)
    g=torch.stack(torch.meshgrid(torch.arange(-R,R+1,device=dev),torch.arange(-R,R+1,device=dev),indexing="ij"),-1).reshape(-1,2); y_l=float(dec(torch.tensor(l_grey+14.))) if False else float(dec(torch.tensor(l_grey)))
    def pairs(Q):
        q=Q.detach(); b=q.round().long(); px=(b[:,None,0]+g[None,:,1]); py=(b[:,None,1]+g[None,:,0]); ok=(px>=0)&(px<W)&(py>=0)&(py<H); d2=(px-q[:,None,0])**2+(py-q[:,None,1])**2; ok&=d2<R*R
        j=torch.arange(len(q),device=dev)[:,None].expand_as(px)[ok]; px,py,d2=px[ok],py[ok],d2[ok]; key=cid[j]*(H*W)+py*W+px
        u,inv=torch.unique(key,return_inverse=True); best=torch.full((len(u),),1e9,device=dev).scatter_reduce(0,inv,d2,"amin"); hit=torch.where(d2<=best[inv])[0]; jj=torch.zeros(len(u),dtype=torch.long,device=dev); jj[inv[hit]]=j[hit]
        pix=u%(H*W); return jj,pix,torch.stack([(pix%W).float(),(pix//W).float()],1)
    def state():
        off_=torch.sparse.mm(So,o)[:,0]; Q=Q0+off_[:,None]*N0; a=torch.sigmoid(torch.sparse.mm(Sa,la)[:,0]); zz=(66+4*z).clamp(55,81); ws=torch.exp((.35*lw[cid]*torch.stack([1-tt,tt],1)).sum(1)).clamp(.2,2.); return off_,Q,a,zz,ws
    def render(pr,Q,a,zz,ws):
        jj,pix,xy=pr; t=Q[nx]-Q[pv]; t=t/t.norm(dim=1,keepdim=True).clamp(min=1e-6); c=cid[jj]; r=xy-Q[jj]; tj=t[jj]; d=-r[:,0]*tj[:,1]+r[:,1]*tj[:,0]; u=(r*tj).sum(1)
        w=ws[jj]*.09*F_/zz[c]; s=torch.sqrt(PSF**2+defoc(zz[c])**2); pf=Phi((d+w/2)/s)-Phi((d-w/2)/s)
        cap=torch.where(last[jj],Phi(-u/s),torch.where(first[jj],Phi(u/s),torch.ones_like(u))); lt=torch.log1p(-(a[jj]*pf*cap).clamp(max=.98)); return torch.exp(torch.zeros(H*W,device=dev).index_add(0,pix,lt)).reshape(H,W)
    for it in range(its):
        off_,Q,a,zz,ws=state()
        if it%25==0: pr=pairs(Q)
        T=render(pr,Q,a,zz,ws); B=bg(); m=enc(B*T+y_l*(1-T)); r=(m-I)/sig; L=((torch.sqrt(1+r*r)-1)*M).sum()/6.                 # /6: neighbouring pixels are not independent (PSF)
        d2=off_[nx]-2*off_+off_[pv]; d2=torch.where(first|last,torch.zeros_like(d2),d2)
        L=L+bend*40*(d2**2).sum()+((off_/off_sd)**2).sum()*.02+bgw*bg.pen()+.5*(z**2).sum()+.5*(lw**2).sum()+.002*(la**2).sum(); opt.zero_grad(); L.backward(); opt.step(); sch.step()
        if verbose and it%100==0: print(it,float(L))
    with torch.no_grad():
        off_,Q,a,zz,ws=state(); pr=pairs(Q); T=render(pr,Q,a,zz,ws); B=bg(); m=enc(B*T+y_l*(1-T)); w=ws*.09*F_/zz[cid]; s=torch.sqrt(PSF**2+defoc(zz[cid])**2); pk=a*(2*Phi(w/2/s)-1)
        qi=Q.round().long(); b=B[qi[:,1].clamp(0,H-1),qi[:,0].clamp(0,W-1)]; con=enc(b)-enc(b*(1-pk)+y_l*pk)
    sp=lambda x:[x[off[i]:off[i+1]].cpu().numpy() for i in range(N)]
    return dict(P=sp(Q),con=sp(con),a=sp(a),off=sp(off_),z=zz.detach().cpu().numpy(),sig=sp(s),w=sp(w),model=m.cpu().numpy(),B=enc(B).detach().cpu().numpy(),T=T.cpu().numpy())
