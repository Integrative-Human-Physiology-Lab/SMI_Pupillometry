# planted lashes with KNOWN place run through the recorder's real copies and roundings (exact decoder output), on the places of real lashes, 8 long openings.
# coefficient of the real picture inside its rounding bin is unknown -> drawn (camera noise NS); plant is copied with the real vectors, its missing part is added and rounded again. variant "stuck": stored numbers may not change (worst case)
import sys
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2b_direct.py").read();exec(s.split('\nif __name__=="__main__":')[0])
from scipy.fft import dctn,idctn
from scipy.spatial import cKDTree as KD
D="../../codec/t/";RG={int(e):(int(H[ep==e].min()),int(H[ep==e].max())) for e in Lg};ALL=sorted(set(f for a,b in RG.values() for f in range(a,b+1)))
if len(sys.argv)>1 and sys.argv[1]=="list":open(D+"rg.txt","w").write("\n".join(str(f-49380) for f in ALL));print("frames",len(ALL),{e:v for e,v in RG.items()});sys.exit()
X0,X1=840,1720;OX=np.arange(-4,4.01,.1);SG=1.5
def mm(n,t,s):return np.memmap(D+"rg."+n,t,"r",shape=(len(ALL),)+s)
def blk(a):h,w=a.shape;return a.reshape(h//4,4,w//4,4).transpose(0,2,1,3)
def unb(b):return b.transpose(0,2,1,3).reshape(b.shape[0]*4,b.shape[1]*4)
def run(a):
    e,g,amp,NS,stuck=a;AF=affs();T=dens(np.nonzero(ep==e)[0]);Uc,_=cost(T,.012);z,m=solve(Uc,.02,.4);Yj=[list(moves(al[i]))[z[i]][1] for i in range(N)];f0,f1=RG[e];fs=np.arange(f0,f1+1);kn=[f for f in fs if f in AF];M=np.array([AF[f] for f in kn]);M=np.stack([[np.interp(fs,kn,M[:,i,j]) for j in range(2)] for i in range(3)],0).transpose(2,0,1)
    lev=mm("lev",np.int16,(272,480,16));mv=mm("mv",np.int16,(272,480,2));mbt=mm("mbt",np.uint8,(68,120));qp=mm("qp",np.uint8,(68,120));hdr=np.fromfile(D+"rg.hdr",np.int32).reshape(-1,4);r=np.random.default_rng(int(e*100+g));yy,xx=np.mgrid[:1088,X0:X1].astype(np.float32);G_=[i for i in range(N) if i%6==g];pl=None;out=[];b0,b1=X0//4,X1//4
    for t,f in enumerate(fs):
        i=ALL.index(f);Tr=np.zeros((1088,X1-X0),np.float32);Pn=[]
        for q in G_:
            y=Yj[q];y=np.c_[y,np.ones(len(y))]@M[t];Pn.append(y);d_=np.r_[0,np.cumsum(np.hypot(*np.diff(y,axis=0).T))];u=np.arange(0,d_[-1],.25);dn=np.c_[np.interp(u,d_,y[:,0]),np.interp(u,d_,y[:,1])];a0=np.maximum(np.floor(dn.min(0)-7),0).astype(int);a1=np.ceil(dn.max(0)+7).astype(int);gx,gy=np.meshgrid(np.arange(a0[0],a1[0]),np.arange(a0[1],a1[1]));d,_=KD(dn).query(np.c_[gx.ravel(),gy.ravel()]);w=np.exp(-.5*(d/SG)**2).reshape(gx.shape);xs=gx[0]+900-X0;ok=(xs>=0)&(xs<X1-X0);yk=(gy[:,0]>=0)&(gy[:,0]<1088);sub=Tr[gy[yk,0][:,None],xs[ok][None]];Tr[gy[yk,0][:,None],xs[ok][None]]=np.minimum(sub,-amp*w[yk][:,ok])
        step=.625*2**(np.repeat(np.repeat(qp[i],4,0),4,1)[:,b0:b1]/6.);ty=np.repeat(np.repeat(mbt[i],4,0),4,1)[:,b0:b1];intra=ty<10
        if pl is None or not hdr[i,1]:pred=np.zeros_like(Tr);new=True
        else:
            v=np.repeat(np.repeat(mv[i][:,b0:b1],4,0),4,1)/4.;pred=cv2.remap(pl,(xx-X0+v[...,0]).astype(np.float32),(yy+v[...,1]).astype(np.float32),cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE);pred[np.repeat(np.repeat(intra,4,0),4,1)]=0;new=False
        d=dctn(blk(Tr-pred),axes=(2,3),norm="ortho");l=lev[i][:,b0:b1].reshape(272,b1-b0,4,4).astype(float);dz=np.where(intra|new,1/3,1/6)[...,None,None];st=step[...,None,None];lim=(1-dz)*st
        c0=r.normal(0,NS,l.shape);c0=np.where(np.abs(c0)<lim,c0,lim*r.uniform(-1,1,l.shape));c=np.where(l==0,c0,np.sign(l)*(np.abs(l)-dz+r.uniform(0,1,l.shape))*st);c=c+d;nl=np.sign(c)*np.floor(np.abs(c)/st+dz)
        if stuck:nl=np.where((intra|new)[...,None,None],nl,l)
        pl=(pred+unb(idctn((nl-l)*st,axes=(2,3),norm="ortho"))).astype(np.float32)
        for q,y in zip(G_,Pn):
            n=np.gradient(y,axis=0);n/=np.hypot(*n.T)[:,None]+1e-9;n=np.c_[-n[:,1],n[:,0]];n*=np.sign((n*NO[q]).sum(1).mean()) or 1;PP=y[:,None]+OX[None,:,None]*n[:,None];pf=lambda A:mc(A,[PP[...,1],PP[...,0]+900-X0],order=1).mean(0)
            a_,b_=pf(pl),pf(Tr);kr=lambda p:np.convolve(-p,np.exp(-.5*(np.arange(-3,3.01,.1)/SG)**2),"same");ka,kb=kr(a_),kr(b_);out.append((e,q,t,f,OX[ka.argmax()]-OX[kb.argmax()],ka.max()/kb.max(),(f-49380)%60))
    return amp,NS,stuck,np.array(out)
if __name__=="__main__":
    J=[(int(e),g,amp,ns,sk) for amp,ns,sk in((4,1.5,0),(8,1.5,0),(15,1.5,0),(4,.8,0),(4,2.5,0),(4,1.5,1),(8,1.5,1)) for e in Lg for g in range(6)]
    with ProcessPoolExecutor(12) as ex:R=list(ex.map(run,J))
    pickle.dump(R,open("detect/codec_replay.pkl","wb"))
    for k in sorted(set(r[:3] for r in R),key=lambda k:(k[2],k[0],k[1])):
        A=np.concatenate([r[3] for r in R if r[:3]==k]);q=[]
        for e,i in set(map(tuple,A[:,:2])):
            o=A[(A[:,0]==e)&(A[:,1]==i)];o=o[np.argsort(o[:,2])];n=len(o);h=np.array_split(o[:,4],4);q.append((abs(o[:n//2,4].mean()-o[n//2:,4].mean()),abs(h[0].mean()-h[3].mean()),abs(o[1::2,4].mean()-o[::2,4].mean())))
        q=np.array(q);bf=A[A[:,6]>=50,4];af=A[(A[:,6]<3),4]
        print("%s%2d grey, noise %.1f: place error per frame mean/median %.2f/%.2f px, darkness kept %.2f | half 1/2 differ %.2f, quarter 1/4 %.2f, alternate frames %.2f | error 10 frames before a full frame %.2f, 3 after %.2f"%("STUCK " if k[2] else "",k[0],k[1],np.abs(A[:,4]).mean(),np.median(np.abs(A[:,4])),A[:,5].mean(),*q.mean(0),np.abs(bf).mean() if len(bf) else -1,np.abs(af).mean() if len(af) else -1),flush=True)
    print("REPLAYDONE")
