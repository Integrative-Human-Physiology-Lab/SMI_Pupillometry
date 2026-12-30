# 1) harder plants: a third of the hairs is NOT in the model (as on the real eye, where 61-72 % of the lash mask is covered) + starts off by 1 px. 2) real eye: every frame fitted without its neighbours (no smoothing over time), then: does the place predicted from the frames before and after agree with the frame's own fit?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_fit.py").read().split('if __name__=="__main__":')[0].replace('if __name__=="__main__" else None',''))
import strand_set as SS;torch.set_num_threads(4)
if len(sys.argv)<2 or "plant" in sys.argv:
    S.MOVE=.03
    for nm,fr in(("mt4a",50006),("mt4",50040)):
        G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]]
        for sd in(30,31,32):
            J,Tr=S.plant(I,G,sd);TT={t:list(v) for t,v in S.TRUE.items()};r=np.random.default_rng(sd);k=np.sort(r.choice(len(Tr),12,replace=False));C=[S.res(Tr[i])+r.normal(0,1.,2) for i in k];T2={t:[v[i] for i in k] for t,v in TT.items()};z=[np.stack([S.fwd(G,t,c) for t in range(len(J))]) for c in C];e=err(z,T2);b=err(fit(C,G,J)["X"],T2);f=lambda v:"%.2f/%.2f"%(np.mean(np.concatenate(v)),np.median(np.concatenate(v)))
            print("HARD PLANT %s seed %d (12 of 18 hairs known): mean/median px start %s -> %s | per hair %s"%(nm,sd,f(e),f(b),np.sort([round(float(v.mean()),2) for v in b]).tolist()),flush=True)
A=SS.strands();RES={}
for nm,fr in(("mt4a",50006),("mt4",50040)):
    G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];C=[S.res(SS.toA(c)) if nm=="mt4a" else S.res(c) for _,c,_ in A];F=fit(C,G,I);F0=fit(C,G,I,reg=(0.,.05));RES[nm]=dict(G=G,C=C,F=F,F0=F0);d=[];mo=[]
    for o in F0["o"]:p=(o[:-2]+o[2:])/2;d.append(np.abs(o[1:-1]-p).mean());mo.append((o-o.mean(0)).std())
    print(nm,"REAL: own fit against the place predicted from the frames before and after, mean px over lashes %.2f (median %.2f, worst %.2f) | own movement beyond the shared one, px: median %.2f, largest %.2f"%(np.mean(d),np.median(d),max(d),np.median(mo),max(mo)));print("   per lash prediction",np.round(d,2).tolist());print("   per lash movement ",np.round(mo,2).tolist());print("   widths",np.round(F["width"],1).tolist(),"| mean darkness",np.round(F["dark"].mean(1),2).tolist(),flush=True)
pickle.dump((RES,A),open("detect/strand_fit.pkl","wb"));print("DONE")
