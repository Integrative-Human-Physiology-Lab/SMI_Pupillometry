# 1 every line of the lash list: lash or shadow? by the 7-frame finder trained with lash shadows (limits from clip 1: 90 % of the 22 known lashes found). 2 independent ruler: does the correction of real_fix.py also bring the lines closer to what THIS finder sees (it never saw the 17-view map)?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clip_real.py").read().split("res={}")[0].replace("clip finder on real frames","shadow check of the lash list"))
import os;T="../../track/";V=json.load(open("../../lashview/lines_before_tracked.json"));G={int(k):[np.array(l) for l in v] for k,v in V["frames"].items()};nm=V["names"];good=sorted(G);ep=np.cumsum(np.r_[0,np.diff(good)>60]);D=pickle.load(open(T+"real_fix.pkl","rb"))
fix={f:D[1-ep[i]%2][f] for i,f in enumerate(good)}   # correction learnt on the other half of the openings
OO=np.arange(-8,8.01,.5)
def prof(M,l):l=rs(l);d=np.gradient(l,axis=0);d/=np.hypot(*d.T)[:,None]+1e-9;n=np.c_[-d[:,1],d[:,0]];return mc(M,[l[:,1,None]+OO*n[:,1:],l[:,0,None]+OO*n[:,:1]],order=1)
n=net("t7");n1=net("t1");R={}
with torch.no_grad():
    v=[];vs=[]
    for i in range(3,len(F)-3):
        p=n(torch.stack([x[F[i+d]] for d in range(-3,4)])[None])[0].float().sigmoid();m,q=up(p[:12].amax(0)),up(p[12]);v+=[samp(m,a[i]) for a in X];vs+=[samp(q,SH[s]) for s in SH]
    lim=np.quantile(np.concatenate(v),.1);lims=np.quantile(np.concatenate(vs),.1);print("limits from clip 1: lash %.3f, shadow %.3f"%(lim,lims))
    C={}
    def g(f):
        if f not in C:
            if len(C)>60:C.clear()
            a=cv2.resize(np.load(T+f"p{f}.npy"),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA);C[f]=c.norm(torch.from_numpy(a[:a.shape[0]//8*8,:a.shape[1]//8*8]).cuda().float()[None,None]/255)[0,0]
        return C[f]
    acc={k:[] for k in("before","after","pushed")};L=[];S=[]
    for f in good:
        fr=[f+d if os.path.exists(T+f"p{f+d}.npy") else f for d in range(-3,4)];p=n(torch.stack([g(q) for q in fr])[None])[0].float().sigmoid();m,q=up(p[:12].amax(0)),up(p[12]);L.append([(samp(m,l)>lim).mean() for l in fix[f]]);S.append([((samp(q,l)>lims)&(samp(m,l)<=lim)).mean() for l in fix[f]])
        for k,Z in(("before",G[f]),("after",fix[f]),("pushed",[l+[20,0] for l in fix[f]])):
            for l in Z:
                P=prof(m,l)
                for a in range(0,max(1,len(P)-6),12):s=P[a:a+12].mean(0);acc[k].append((OO[s.argmax()],s.max()))
mc2_gpu.release();L,S=np.array(L),np.array(S);e=np.unique(ep);LO=np.array([L[ep==q].mean(0) for q in e]);SO=np.array([S[ep==q].mean(0) for q in e])
for k,a in acc.items():a=np.array(a);b=abs(a[a[:,1]>lim,0]);print("ruler from the other finder, %-7s: a lash within 8 px %.2f | median %.2f px, under 1 px %.2f, under 2 px %.2f"%(k,(a[:,1]>lim).mean(),np.median(b),(b<1).mean(),(b<2).mean()))
o=np.argsort(LO.mean(0));print("line: share of its length seen as lash / as shadow only (mean over %d openings)"%len(e));print("  ".join("%s %.2f/%.2f"%(nm[i],LO[:,i].mean(),SO[:,i].mean()) for i in o));pickle.dump(dict(L=L,S=S,ep=ep,nm=nm,lim=lim,lims=lims),open("detect/shadow_check.pkl","wb"));print("SHADOWCHECKDONE")
