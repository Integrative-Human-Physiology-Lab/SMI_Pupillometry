import sys,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from sandbox import *
quick="quick" in sys.argv;TR=[31,34,37] ;TE=[32,33,35,36,38,39] if not quick else [35];Ftr=[frame(n) for n in TR];Fte=[frame(n) for n in TE];out=[];t0=time.time()
flat=[]
for F in Fte:          # no-lash control: background only
    b=newframe()[1];op=torch.optim.Adam([b],lr=.04)
    for i in range(160):
        op.zero_grad();e=(R.enc(torch.exp(bgfield(b)))-F["g"])*F["m"];l=(torch.sqrt(e*e+1)-1).sum()/F["m"].sum()+reg(b*0,b);l.backward();op.step()
    flat.append(float(((e**2).sum()/F["m"].sum())**.5))
print("no lashes, background only: %.2f grey"%np.mean(flat),flush=True)
for a,b in itertools.product((-1,1),(-1,1)) if not quick else [(-1,-1)]:
    side=[a,b,b,b,b];z0=[[73+s*d]*2 for s,d in zip(side,(5.5,4,4.5,3,4))]
    S,tr=fit(Ftr,z0,side,260 if not quick else 40);r=[test(S,F) for F in Fte];e=[q[0] for q in r]
    print("K %s, trident %s focus: fit %.2f, unseen frames %.2f"%(*["nearer than" if s<0 else "beyond" for s in(a,b)],tr,np.mean(e)),"each",np.round(e,2).tolist(),"| z",S["z"].cpu().numpy().round(1).tolist(),"| width mm",S["w"].exp().cpu().numpy().round(3).tolist(),"| dark",torch.sigmoid(S["rho"]).cpu().numpy().round(2).tolist(),"| %.0f s"%(time.time()-t0),flush=True)
    out.append(dict(K=a,tri=b,fit=tr,test=e,z=S["z"].tolist(),w=S["w"].exp().tolist(),rho=torch.sigmoid(S["rho"]).tolist()));np.save("detect/sandbox_%d%d.npy"%(a,b),np.array([q[1] for q in r]))
if not quick:json.dump(dict(train=TR,test=TE,flat=flat,runs=out),open("detect/sandbox.json","w"))
