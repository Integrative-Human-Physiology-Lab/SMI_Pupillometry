"""BLEND (idea 187): every lash tool we have -> one direction-resolved lash map -> lines. For each spot and each of 12 directions, each view is asked: how bright is the line through here in this direction, and how much does it differ from both sides (3, 6, 11 px at .6 scale)? A small net learns the mix from traced lashes of the OTHER clips.
SETS: which tools take part. 'any' = tools that need only the single frame (runs on any frame of any video); 'page' = + marking page views that use neighbouring frames and other nets.
Left out on purpose: clumplines, lashmix, clumpshadow, shadowbelow, faintshadow (partly made from the tracings)."""
import sys,os,json,urllib.request as u,numpy as np,cv2,torch,torch.nn.functional as F
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
G="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/";M=G+"centreline/mark5/";TL="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/";sys.path[:0]=[LD.CODE+"quill",LD.CODE+"mark5",TL,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
import views as QV,clipnet as cn,mc2_gpu
cv2.setNumThreads(4);NB=12;Z=.6;HH,WW=648,576;dev="cuda";TH=np.arange(NB)*np.pi/NB
STILL=[k for k in QV.NAMES];NET=["lashnet","ucs"];OTHER=["ourlash","irisnet","sam","shadownet","trails","dirchange","lashfree","lidmed","who","moved","dark","dmin","event","flow","still","bgmax","rgb","lidres","lidstd"]
SETS={"raw picture":["raw"],"17 still views":STILL,"lash network (EyelashNet)":["lashnet"],"curve network (UCS)":["ucs"],"new finder t2":["t2"],"Line direction view":["orient"],"lash network + t2":["lashnet","t2"],"any: views + both networks":STILL+NET,"any + t2":STILL+NET+["t2"],"page: everything":STILL+NET+OTHER,"page + t2":STILL+NET+OTHER+["t2"]}
_t2=None
def t2(I):
    global _t2
    if _t2 is None:_t2=cn.ClipNet().to(dev);_t2.load_state_dict(torch.load(TL+"t2.pt",map_location=dev,weights_only=True));_t2.eval()
    q=cv2.resize(I,None,fx=Z,fy=Z,interpolation=cv2.INTER_AREA)[:HH,:WW]
    with torch.no_grad():return _t2(cn.norm(torch.from_numpy(q.copy()).to(dev).float()[None,None]/255).expand(1,7,-1,-1))[0,:12].float()
def grey(a):
    a=a.astype(np.float32);return a if a.ndim==2 else a.max(2)
def pic(f,k):
    I=cv2.imread(f"{M}f/{f}.png",0)
    if k in STILL:a=QV.view(k,I,(0,1080,0,787))
    elif k in NET and os.path.exists(f"{M}v/{k}/{f}.png"):a=cv2.imread(f"{M}v/{k}/{f}.png")
    else:a=cv2.imdecode(np.frombuffer(u.urlopen(f"http://127.0.0.1:8765/v/{k}/{f}.png",timeout=120).read(),np.uint8),1)
    return cv2.resize(grey(a),None,fx=Z,fy=Z,interpolation=cv2.INTER_AREA)[:HH,:WW]/255
def kern(th,sa,sc,r=19):
    y,x=np.mgrid[-r:r+1,-r:r+1].astype(np.float32);a=x*np.cos(th)+y*np.sin(th);c=-x*np.sin(th)+y*np.cos(th);k=np.exp(-a**2/2/sa**2-c**2/2/sc**2);return k/k.sum()
KS=torch.tensor(np.array([kern(t,3,.8) for t in TH]+[kern(t,8,1.) for t in TH]),dtype=torch.float32)[:,None]
def shift(m,i,o):       # m sampled o px to the side of direction i
    dx,dy=-np.sin(TH[i])*o,np.cos(TH[i])*o;t=torch.tensor([[1,0,2*dx/(WW-1)],[0,1,2*dy/(HH-1)]],dtype=torch.float32,device=dev)[None];return F.grid_sample(m[None,None],F.affine_grid(t,(1,1,HH,WW),align_corners=True),align_corners=True,padding_mode="border")[0,0]
NF=8
@torch.no_grad()
def feats(f,k):         # 12 x 8 x H x W, half precision
    I=cv2.imread(f"{M}f/{f}.png",0);o=torch.empty(NB,NF,HH,WW,dtype=torch.float16,device=dev);own=None
    if k=="t2":own=t2(I)/6;a=own.amax(0)
    else:a=torch.from_numpy(pic(f,k).copy()).float().to(dev)
    R=F.conv2d(F.pad(a[None,None],(19,)*4,mode="replicate"),KS.to(dev))[0];bg=torch.from_numpy(cv2.GaussianBlur(a.cpu().numpy(),(0,0),8)).to(dev)
    for i in range(NB):
        s,l=R[i],R[i+NB];S={d:(shift(s,i,d),shift(s,i,-d)) for d in(2,4,7)};L4=shift(l,i,4),shift(l,i,-4);o[i]=torch.stack([own[i] if own is not None else s,s-(S[2][0]+S[2][1])/2,s-(S[4][0]+S[4][1])/2,s-(S[7][0]+S[7][1])/2,torch.minimum((s-S[4][0]).abs(),(s-S[4][1]).abs())*torch.sign(s-S[4][0])*((s-S[4][0])*(s-S[4][1])>0),l-(L4[0]+L4[1])/2,(S[4][0]-S[4][1]).abs(),bg])
    return o
def rs(x,n=2.):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def tang(x):t=np.gradient(x,axis=0);return t/np.maximum(np.hypot(*t.T),1e-6)[:,None]
def traced():
    Q=json.load(open(M+"lines.json"))["lines"];K=json.load(open(M+"marks.json"));bad={(v["line"],v["view"]) for v in K.values() if v.get("kind")=="verdict" and v["says"]=="wrong"};o={}
    for f in FULL:o[f]=[rs(np.array(q["pts"],float)-[900,0]) for q in Q if q["frame"]==f and (q["line"],q["view"]) not in bad]
    return o
CLIP={50006:0,50040:0,42616:1,42954:2,42966:2,42716:4};FULL=list(CLIP)
def samples(L,rng):     # rows x,y,dir,label,weight at .6 scale
    r=[];m=np.full((1080,960),255,np.uint8);[cv2.polylines(m,[x.round().astype(np.int32)],False,0,1) for x in L];D=cv2.distanceTransform(m,cv2.DIST_L2,5)
    for x in L:
        t=tang(x);a=np.arctan2(t[:,1],t[:,0])%np.pi;b=np.round(a/np.pi*NB).astype(int)%NB;n=np.c_[-t[:,1],t[:,0]]
        for _ in range(2):r.append(np.c_[x+rng.normal(0,.7,x.shape),b,np.ones(len(x)),np.ones(len(x))])
        w=(b+rng.integers(3,10,len(b)))%NB;r.append(np.c_[x,w,np.zeros(len(x)),np.full(len(x),.7)])
        s=x+n*(rng.choice([-1,1],len(x))*rng.uniform(4.5,7,len(x)))[:,None];k=D[s[:,1].round().astype(int).clip(0,1079),s[:,0].round().astype(int).clip(0,959)]>4;r.append(np.c_[s,b,np.zeros(len(x)),np.ones(len(x))][k])
    P=np.concatenate(L);yy,xx=np.mgrid[0:1080,0:787];d=D[:,:787];ang=np.concatenate([r[i][:,2] for i in range(0,len(r),4)])
    for c,n,w in((((d>7)&(d<30)&(yy>P[:,1].min()-100)&(yy<P[:,1].max()+100)),5000,.5),(d>40,7000,1.)):
        i=rng.choice(c.sum(),n);b=np.where(rng.random(n)<.6,rng.choice(ang,n),rng.integers(0,NB,n));r.append(np.c_[xx[c][i],yy[c][i],b,np.zeros(n),np.full(n,w)])
    r=np.concatenate(r);r[:,:2]=(r[:,:2]+.5)*Z-.5;r=r[(r[:,0]>1)&(r[:,0]<WW-2)&(r[:,1]>1)&(r[:,1]<HH-2)];return r
class Mix(torch.nn.Module):
    def __init__(s,n,mu,sd):
        super().__init__();s.register_buffer("mu",mu);s.register_buffer("sd",sd);h=64;s.n=torch.nn.Sequential(torch.nn.Dropout(.1),torch.nn.Linear(n,h),torch.nn.GELU(),torch.nn.Dropout(.3),torch.nn.Linear(h,h),torch.nn.GELU(),torch.nn.Linear(h,1))
    def forward(s,x):return s.n(((x-s.mu)/s.sd).clamp(-6,6))[...,0]
def train(X,y,w,seeds=3,steps=1500):
    o=[];mu,sd=X.mean(0),X.std(0)+1e-3
    for q in range(seeds):
        torch.manual_seed(q);n=Mix(X.shape[1],mu,sd).to(dev);op=torch.optim.AdamW(n.parameters(),2e-3,weight_decay=.1);sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,steps);p=(y>0).nonzero()[:,0];z=(y==0).nonzero()[:,0]
        for _ in range(steps):
            j=torch.cat([p[torch.randint(len(p),(1024,),device=dev)],z[torch.randint(len(z),(3072,),device=dev)]]);l=(F.binary_cross_entropy_with_logits(n(X[j]),y[j],reduction="none")*w[j]).mean();op.zero_grad();l.backward();op.step();sc.step()
        o.append(n.eval())
    return o
@torch.no_grad()
def run(nets,f,K):       # -> 12 x H x W logits; the views wait in main memory, the card gets one direction and 80 rows at a time
    C=[feats(f,k).cpu() for k in K];o=torch.empty(NB,HH,WW)
    for i in range(NB):
        for y in range(0,HH,81):x=torch.cat([q[i,:,y:y+81] for q in C],0).to(dev).float().permute(1,2,0);o[i,y:y+81]=(sum(n(x) for n in nets)/len(nets)).cpu()
    return o.numpy()
from tracer import trace
