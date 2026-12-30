# OMEGA, breeding: options swap single lashes (tip, bend, length) and mutate, short refits from the parent's lid motion; selection on the open even frames only. Physical bounds: tips .8-9 mm. Final test: shadows in the blink frames. Same with mirrored shadows as control
import sys,pickle,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,torch
import omega2 as A
from multiprocessing import Pool
def child(a):
    g,flip,it,s0=a;o=A.option(g["seed"]);n=len(o["names"]);
    Q0=o["Q"];o["ext"]=np.array(g["ext"]);fake=np.random.default_rng(0)
    # rebuild the drawn length for the inherited extension
    q=[];S=[]
    for i,e in enumerate(o["ext"]):
        b=Q0[i,:40].numpy();t=np.linspace(0,1,40);c=[np.polyfit(t[18:],b[18:,k],2) for k in(0,1)];s=np.linspace(1,1+e,A.NE+1)[1:];x=np.c_[np.polyval(c[0],s),np.polyval(c[1],s)];q.append(np.vstack([b,x+b[-1]-[np.polyval(c[0],1),np.polyval(c[1],1)]]));S.append(np.r_[t,s]/(1+e))
    o["Q"]=torch.tensor(np.stack(q),dtype=torch.float32);o["S"]=torch.tensor(np.stack(S),dtype=torch.float32);o["root"]=1.36;o["sig"]=1.5;fr=A.EV;ix=[A.O.FR.index(f) for f in fr];i0=fr.index(A.d["f0"]);sh=[j for j,f in enumerate(fr) if f in A.O.SF];j=[ix[k] for k in sh]
    p=dict(tip=torch.tensor(g["tip"],dtype=torch.float32),b=torch.tensor(g["b"],dtype=torch.float32),c=torch.tensor(g["c"],dtype=torch.float32));w=torch.tensor(g["w"]);tr=torch.tensor(g["tr"]);V=[w,tr,p["tip"],p["b"],p["c"]];[v.requires_grad_(True) for v in V];opt=torch.optim.Adam([dict(params=[w],lr=.004),dict(params=[tr],lr=.02),dict(params=[p["tip"],p["b"]],lr=.04),dict(params=[p["c"]],lr=.1)]);ex=torch.tensor(o["ext"],dtype=torch.float32)
    for k in range(it):
        s=s0 if k<it//2 else 2;X=A.shape(o,p);Y=A.O.posed(X,w,tr);u=A.O.proj(Y);e=A.O.samp(A.EM[s][ix],u);v=A.focus(Y);E=((e*v)[:,:,:40].sum(-1)/v[:,:,:40].sum(-1)).mean();top=e[:,:,40:].mean(-1).topk(4,0).values.mean(0);q_,hit=A.O.shadow(Y[sh]);q_=q_*torch.tensor([-1.,1.])+torch.tensor([560.,0]) if flip else q_;ok=A.O.samp(A.OKM[j],q_)*hit;vv=A.O.samp(A.DM[s][j],q_)*ok
        S_=(vv.sum((0,2))/(ok.sum((0,2))+60)).mean();reg=.03*((tr/1.5)**2).sum(-1).mean()+((w[1:]-w[:-1])**2).sum(-1).mean()+.02*((tr[1:]-tr[:-1])**2).sum(-1).mean()+10*(w[i0]**2).sum()+10*(tr[i0]**2).sum()+.08*((p["c"]/4)**2).mean()+.03*(p["b"]**2).mean()+2*(torch.relu(p["tip"]-9)**2+torch.relu(.8-p["tip"])**2).mean()
        # two lashes may not claim the same streak: overlap of shadows counts once
        loss=-4*E-4*((top-.33)*ex*(ex>0)).sum()/n+reg-.5*S_;opt.zero_grad();loss.backward();opt.step()
    [v.requires_grad_(False) for v in V];return dict(seed=g["seed"],ext=list(map(float,o["ext"])),tip=p["tip"].numpy().copy(),b=p["b"].numpy().copy(),c=p["c"].numpy().copy(),w=w.numpy().copy(),tr=tr.numpy().copy(),loss=float(loss),E=float(E),S=float(S_),names=o["names"],own=o["own"],o=dict(Q=o["Q"],S=o["S"]))
def test(a):
    g,flip=a;o=A.option(g["seed"]);o["Q"],o["S"]=g["o"]["Q"],g["o"]["S"];o["ext"]=np.array(g["ext"]);o["root"]=1.36;o["sig"]=1.5;p={k:torch.tensor(g[k]) for k in("tip","b","c")};X=A.shape(o,p);_,wb,tb,*_=A.fit(o,0,A.BL,260,frozen=p);_,wo,to,*_=A.fit(o,0,A.OD,260,frozen=p);Yb=A.O.posed(X,wb,tb);r=A.O.ridge_err(A.d,A.O.proj(A.O.posed(X,wo,to)),A.OD);per=A.dark(Yb,A.BL,0,flip,True)
    g=dict(g);g.update(blink=[A.dark(Yb,A.BL,x,flip)[0] for x in A.DX],per=per,miss=float(np.nanmean(r[:,0])),wb=wb,tb=tb,wo=wo,to=to);return g
def main():
    t=time.time();R=pickle.load(open("detect/omega2.pkl","rb"));out={}
    with Pool(4,A.init) as P:
        for tag,flip in(("real",False),("mirror",True)):
            rng=np.random.default_rng(1);pop=[dict(seed=r["seed"],ext=r["ext"],tip=np.clip(r["p"]["tip"].numpy(),.8,9),b=r["p"]["b"].numpy(),c=r["p"]["c"].numpy(),w=r["w"].numpy(),tr=r["tr"].numpy(),names=r["names"]) for r in R if r["use"] and r["flip"]==flip and len(r["names"])==8 or r["use"] and r["flip"]==flip and len(r["names"])==12]
            pop=[dict(g,**{}) for g in pop if len(g["names"])==12][:24];pop=P.map(child,[(g,flip,120,4) for g in pop],chunksize=1);print(tag,"start",len(pop),"best loss %.2f"%min(g["loss"] for g in pop),flush=True)
            for gen in range(6):
                pop.sort(key=lambda g:g["loss"]);pop=pop[:16];K=[]
                for _ in range(28):
                    i=min(int(rng.exponential(5)),len(pop)-1);k=min(int(rng.exponential(7)),len(pop)-1);a,b=pop[i],pop[k];g={z:(np.array(a[z]).copy() if z in("tip","b","c","ext","w","tr") else a[z]) for z in("seed","ext","tip","b","c","w","tr","names")}
                    m=rng.random(12)<.35
                    for z in("tip","b","ext"):g[z][m]=np.array(b[z])[m]
                    for x in np.flatnonzero(rng.random(12)<.25):g["tip"][x]=rng.uniform(1,8.5);g["b"][x]=rng.normal(0,.6)
                    for x in np.flatnonzero(rng.random(12)<.1):g["ext"][x]=rng.choice([0,.15,.3,.5])
                    K.append((g,flip,120,4))
                pop+=P.map(child,K,chunksize=1);print("  gen",gen,"best %.3f, tenth %.3f, %.0f s"%(*np.sort([g["loss"] for g in pop])[[0,9]],time.time()-t),flush=True)
            pop.sort(key=lambda g:g["loss"]);out[tag]=P.map(test,[(g,flip) for g in pop[:16]],chunksize=1)
    pickle.dump(out,open("detect/omega3.pkl","wb"));i0=A.DX.index(0)
    for tag,B in out.items():
        b=np.array([g["blink"] for g in B]);print("\n%s: final 16 | blink darkness %.2f (best by fit %.2f), moved aside %.2f | lash miss unseen %.2f px"%(tag,b[:,i0].mean(),b[0,i0],np.delete(b,[i0-1,i0,i0+1],1).mean(),np.mean([g["miss"] for g in B])));print("  by sideways move",dict(zip(A.DX,b.mean(0).round(2).tolist())),"\n  tail",[g["own"] for g in B],"parents",len({g["seed"] for g in B}))
        for i,n in enumerate(B[0]["names"]):T=[g["tip"][i] for g in B];print("  %-15s tip %.1f +- %.1f | longer %.0f %% | own blink shadow %.2f"%(n,np.mean(T),np.std(T),100*np.mean([g["ext"][i] for g in B]),np.mean([g["per"][0][i] for g in B])))
    print("%.0f s"%(time.time()-t))
if __name__=="__main__":main()
