# NO LASHES, NO LAMP: do the dark streaks stay with the EYE (vessels, skin of the white) or travel with the LID (shadows)? free pictures, same targets, masks, folds and score as clump_light.py.
# Y_i(x,y) = E(x,y) + sum_s M_s(x, y - s * lid_i(x)); every picture is free (with a ridge), learnt on 6 lid heights, scored on the 2 left out
import sys,re
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_light.py").read();sys.argv=["x","8","1","1"];exec(src[:src.index("def setup")]+src[src.index("MKS=torch.stack"):src.index("def model(")])
LIDS=torch.stack([T(np.interp(np.arange(WW)*4,np.arange(787),L.lid[i]))/4 for i in use]);LIDS=LIDS-LIDS.mean(0);print("lid heights at the middle, px:",(LIDS[:,WW//2]*4).cpu().numpy().round(0),"| mask px",[int(m.sum()) for m in MKS],"| target norm",[round(float((Yf[i]**2).sum()),2) for i in use])
yy,xx_=torch.meshgrid(torch.arange(HH,device=dv).float(),torch.arange(WW,device=dv).float(),indexing="ij");PAD=60
def warp(M,i,s):   # M on a taller canvas, value at (x, y - s*lid_i(x))
    v=yy-s*LIDS[i][None]+PAD;v0=v.floor().clamp(0,HH+2*PAD-2);f=v-v0;v0=v0.long();x=xx_.long();return M[v0,x]*(1-f)+M[v0+1,x]*f
def zc(J,m):return (J-(J*m).sum()/m.sum())*m
def fit(sp,lam,tr,te,it=250):
    P=[torch.zeros(HH+2*PAD,WW,device=dv,requires_grad=True) for _ in sp];o=torch.optim.LBFGS(P,lr=1.,max_iter=it,history_size=10,line_search_fn="strong_wolfe");pr=lambda i:zc(blur(sum(warp(p,i,s) for p,s in zip(P,sp))[None,None],1.)[0,0],MKS[i])
    def cl():o.zero_grad();l=sum(((Yf[i]-pr(i))**2).sum() for i in tr)+lam*sum((p**2).sum() for p in P);l.backward();return l
    o.step(cl)
    with torch.no_grad():return [float(2*(pr(i)*Yf[i]).sum()-(pr(i)**2).sum()) for i in te],np.mean([float(2*(pr(i)*Yf[i]).sum()-(pr(i)**2).sum()) for i in tr])
def score(sp):
    b=None
    for lam in(.3,1.,3.):
        q={};[q.update(zip(te,fit(sp,lam,[i for i in use if i not in te],te)[0])) for te in FO];v=[q[i] for i in sorted(q)]
        if b is None or np.mean(v)>np.mean(b[0]):b=(v,lam)
    return b
FO=[(0,4),(1,5),(2,6),(3,7)]
for n,sp in [("stays with the eye",[0.])]+[("travels, %.2f of the lid's speed"%s,[s]) for s in(.25,.5,.75,1.,1.25,1.5,2.)]+[("eye + lid speed 1",[0.,1.]),("eye + 1.25",[0.,1.25]),("eye + 1.5",[0.,1.5]),("eye + .75",[0.,.75]),("eye + 1 + 1.5",[0.,1.,1.5])]:
    v,l=score(sp);print("%-34s explains %.3f of unseen lid heights | per height %s (ridge %.1f)"%(n,np.mean(v),np.round(v,2),l),flush=True)
