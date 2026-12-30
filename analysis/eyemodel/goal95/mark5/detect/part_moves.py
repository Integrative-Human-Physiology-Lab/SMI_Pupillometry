# which way does each PART of the streak pattern go when the lid goes down 1 px? no lashes, no lamp. one free picture per part, moved by (vx,vy) x lid shift; learnt on 6 lid heights, scored on the 2 left out.
# control: the same after shuffling the lid heights among the pictures (keeps the pictures, breaks the link with the lid)
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/what_moves.py").read();exec(src[:src.index("def warp")])
import cv2,itertools
SD=LIDS[:,WW//2];print("lid shift px (page)",(4*SD).cpu().numpy().round(1));V=[(a,b) for a in np.arange(-1.5,1.51,.25) for b in np.arange(-.5,2.01,.25)]
yg,xg=torch.meshgrid(torch.linspace(-1,1,HH,device=dv),torch.linspace(-1,1,WW,device=dv),indexing="ij");G0=torch.stack([xg,yg],-1);F=torch.nn.functional
Y=torch.stack([Yf[i] for i in use]);M=MKS.float()
def reg(sd,vx,vy,sgn):   # pictures moved back to lid shift 0 (sgn=+1), or forward (-1)
    g=G0[None].repeat(len(sd),1,1,1);g[...,0]+=sgn*(vx*sd*2/(WW-1))[:,None,None];g[...,1]+=sgn*(vy*sd*2/(HH-1))[:,None,None];return g
def maps(sd):          # per speed: squared error and power maps of the held-out prediction
    E=[];P=[];W=[]
    for vx,vy in V:
        g=reg(sd,vx,vy,1);A=F.grid_sample((Y*M)[:,None],g,align_corners=True)[:,0];B=F.grid_sample(M[:,None],g,align_corners=True)[:,0];e=torch.zeros_like(Y);w=torch.zeros_like(Y)
        for te in FO2:
            tr=[i for i in range(len(use)) if i not in te];n=B[tr].sum(0);m=A[tr].sum(0)/(n+1.)
            for i in te:
                gi=reg(sd[i:i+1],vx,vy,-1);p=F.grid_sample(m[None,None],gi,align_corners=True)[0,0];ok=(F.grid_sample((n>=2.5).float()[None,None],gi,align_corners=True)[0,0]>.9)*M[i];e[i]=(Y[i]-p)**2*ok;w[i]=ok;P_=Y[i]**2*ok;P.append(P_) if False else None
        E.append(e);W.append(w)
    return torch.stack(E),torch.stack(W)
FO2=[(0,4),(1,5),(2,6),(3,7)];XB=[(150,250),(250,330),(330,420),(420,520),(520,640),(640,770)]
def table(sd):
    E,W=maps(sd);C=W.min(0).values;out=[]     # only pixels every speed can predict
    for a,b in XB+[(100,787)]:
        s=slice(a//4,b//4);pw=(Y**2*C)[:,:,s].sum((1,2));sc=1-(E*C[None])[:,:,:,s].sum((1,2,3))/pw.sum().clamp(min=1e-9);out.append((sc.cpu().numpy(),float(C[:,:,s].sum())))
    return out
T0=table(SD);ix={v:n for n,v in enumerate(V)};rs=np.random.default_rng(0);SH=[table(SD[torch.as_tensor(rs.permutation(8),device=dv)]) for _ in range(40)]
for n,(a,b) in enumerate(XB+[(100,787)]):
    s,c=T0[n];o=np.argsort(-s)[:4];mx=np.array([t[n][0].max() for t in SH]);print("x %3d-%3d (%5d px): best %.2f at (sideways,down)=%s | next %s | stays %.2f | with the lid (0,1) %.2f | lid heights shuffled: median best %.2f, as good %d of 40"%(a,b,c,s[o[0]],V[o[0]],[(tuple(float(q) for q in V[k]),round(float(s[k]),2)) for k in o[1:]],s[ix[(0.,0.)]],s[ix[(0.,1.)]],np.median(mx),(mx>=s.max()).sum()),flush=True)

# what the clump + nose lamp model would do: 12 planted shadows (random heights as in the sanity test), same table
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read());rng.manual_seed(7);Q=[]
for r in range(12):
    with torch.no_grad():Z=plant(model(rnd(G14),D14,list(use))[0],.25)
    Y=torch.stack([Z[n]*M[n] for n in range(8)]);Q.append([V[int(np.argmax(t[0]))]+(float(t[0].max()),) for t in table(SD)])
for n,(a,b) in enumerate(XB+[(100,787)]):q=np.array([x[n] for x in Q]);print("MODEL SHADOWS x %3d-%3d: sideways median %.2f (%.2f to %.2f), down %.2f (%.2f to %.2f), score %.2f"%(a,b,np.median(q[:,0]),*np.percentile(q[:,0],[10,90]),np.median(q[:,1]),*np.percentile(q[:,1],[10,90]),np.median(q[:,2])))
