# inverse: every straight streak found by rule -> for each height profile (top, bottom) and lamp, the line in the picture where its caster must be -> is there a dark lash along it, at all lid heights with the SAME heights? control: the same caster curves slid sideways 15-90 px, same search
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from gpu_means import *
use=range(8);NP=24;v=torch.linspace(0,1,NP,device=dv);HG=T(np.arange(1.,7.01,.25));H0,H1=torch.meshgrid(HG,HG,indexing="ij");sel=((H1-H0).abs()<=3.);H0,H1=H0[sel],H1[sel];PQ=H0[:,None]+(H1-H0)[:,None]*v
def ridge(s,i,need=0):   # s (B,NP,2) full px, direction-aware ridge, mean along
    t=torch.gradient(s,dim=1)[0];t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);r=(s/2).round().long();g=(r[...,0]>=0)&(r[...,0]<394)&(r[...,1]>=0)&(r[...,1]<540);x=r[...,0].clamp(0,393);y=r[...,1].clamp(0,539);k=K[i][:,y,x];tx,ty=t[...,0],t[...,1];w=10*(-(k[0]*ty**2+k[1]*tx**2-2*k[2]*tx*ty)+(k[0]*tx**2+k[1]*ty**2+2*k[2]*tx*ty));return w,g,k[3]
# streaks per lid height: straight lines between two rows below the lid, x kept relative
TOP,BOT=135,215;Sx=T(np.arange(230,520,2.));Sl=T(np.arange(-90,31,3.));A0,A1=torch.meshgrid(Sx,Sl,indexing="ij");A0,A1=A0.reshape(-1),A1.reshape(-1);SK=[]
for i in use:
    y0=float(L.lid[i][380]);x=A0[:,None]+A1[:,None]*v;y=(y0+TOP+(BOT-TOP)*v)[None].expand_as(x);w,g,ok=ridge(torch.stack([x,y],-1),i);ok=(ok>0)&g;n_=ok.float().sum(1);sc=torch.where(n_>=.7*NP,(w*ok).sum(1)/n_.clamp(min=1),torch.full_like(n_,-9.));SK.append(sc)
S_=torch.stack(SK);vis=S_>-9;tot=torch.where(vis,S_,torch.zeros_like(S_)).sum(0)/vis.float().sum(0).clamp(min=1);tot[vis.float().sum(0)<4]=-9
pk=[];t2=tot.clone()
while len(pk)<9:
    b=int(t2.argmax())
    if t2[b]<.5:break
    pk.append((float(A0[b]),float(A1[b]),float(t2[b])));m0,m1=A0[b],A0[b]+A1[b];t2[((A0-m0).abs()<14)&((A0+A1-m1).abs()<22)]=-9
print("streaks (x at the top row, sideways change over 80 px, strength):",[(round(a),round(b),round(c,2)) for a,b,c in pk])
def refine(i,x0,sl):   # same streak at this lid height, small move allowed
    d=((A0-x0).abs()<=12)&((A1-sl).abs()<=12);q=torch.where(d,S_[i],torch.full_like(S_[i],-9.));b=int(q.argmax());return None if q[b]<.3 else (float(A0[b]),float(A1[b]))
def back(px,Lp,h):S=lift(px,0.);S=S-C;d=Lp-S;d=d/d.norm(dim=-1,keepdim=True);q=(S*d).sum(-1);r=12+h;return cam(S[None]+d[None]*(-q+torch.sqrt((q*q-144+r*r).clamp(min=0)))[...,None])
SHF=[0]+[s for s in range(-90,91,5) if abs(s)>=15];RES=[]
for a,(x0,sl,st) in enumerate(pk):
    best={}
    for lamp in("near","far"):
        W=[]
        for i in use:
            r=refine(i,x0,sl)
            if r is None:W.append(None);continue
            y0=float(L.lid[i][380]);px=torch.stack([r[0]+r[1]*v,y0+TOP+(BOT-TOP)*v],-1);c=back(px,LP[lamp],PQ);W.append([])
            for s in SHF:
                q=c+T([s,0.]);w,g,ok=ridge(q,i);up=(q[...,1]>T(np.interp(q[...,0].cpu().numpy(),np.arange(787),L.lid[i])))&g&(ok==0);W[-1].append(torch.where(up.float().sum(1)>=.6*NP,(w*up).sum(1)/up.float().sum(1).clamp(min=1),torch.full((len(PQ),),float("nan"),device=dv)))
            W[-1]=torch.stack(W[-1])
        g=[w for w in W if w is not None]
        if len(g)<4:continue
        G=torch.stack(g).cpu().numpy();o=[]   # lids x shifts x profiles
        for s in range(len(SHF)):
            h=[]
            for i in range(len(G)):
                m=np.delete(G[:,s],i,0);n_=np.isfinite(m).sum(0);mm=np.where(n_>=3,np.nanmean(m,0),-9);b=mm.argmax()
                if mm[b]>-9 and np.isfinite(G[i,s,b]):h.append((G[i,s,b],b))
            o.append((np.mean([q[0] for q in h]) if len(h)>=3 else np.nan,int(np.median([q[1] for q in h])) if h else 0))
        z_=np.array([q[0] for q in o]);w=z_[1:][np.isfinite(z_[1:])];b=o[0][1];best[lamp]=(z_[0],(1+(w>=z_[0]).sum())/(1+len(w)),len(w),round(float(H0[b]),2),round(float(H1[b]),2))
    RES.append((a,x0,sl,st,best));print("streak %d x %d slope %d |"%(a,x0,sl)," | ".join("%s: lash ridge %.2f p %.2f of %d, height top %.2f bottom %.2f mm"%(l,*q) for l,q in best.items()),flush=True)
pickle.dump((pk,RES),open("detect/streak_to_lash.pkl","wb"))
im=[]
for i in(0,2):
    f=L.FR[i];y=int(L.lid[i][380])-10;V=cv2.createCLAHE(3,(6,6)).apply(np.nan_to_num(L.M[f]["mean"]).clip(0,255).astype(np.uint8));V=cv2.resize(cv2.cvtColor(V,cv2.COLOR_GRAY2BGR)[y:y+260,200:630],None,fx=2.1,fy=2.1,interpolation=cv2.INTER_CUBIC);pal=[(60,220,60),(0,200,255),(255,160,40),(80,80,255),(255,80,255),(255,255,60),(180,255,180),(140,180,255),(220,220,220)]
    for a,x0,sl,st,B in RES:
        r=refine(i,x0,sl)
        if r is None or not B:continue
        l=min(B,key=lambda q:B[q][1]);y0=float(L.lid[i][380]);px=torch.stack([r[0]+r[1]*v,y0+TOP+(BOT-TOP)*v],-1);c=back(px,LP[l],(B[l][3]+(B[l][4]-B[l][3])*v)[None])[0].cpu().numpy();px=px.cpu().numpy()
        for q,th in((px,3),(c,2)):cv2.polylines(V,[np.round((q-[200,y])*2.1).astype(np.int32)],False,pal[a],th,16)
        for q in(px[-1],c[0]):cv2.putText(V,str(a),tuple(int(e) for e in (q-[200,y])*2.1),0,.6,pal[a],2,16)
    im.append(V)
cv2.imwrite("nets/streak_to_lash.png",np.vstack(im))
