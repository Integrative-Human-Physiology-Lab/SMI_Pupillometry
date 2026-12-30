import pickle,json,numpy as np,rt,rt3,lash_strip as S
B=pickle.load(open(S.K.OUT+"rt3.pkl","rb"))[0];F=rt.FF[0]
T=sorted(B,key=lambda x:(min(x["h"]),x["h"][min(x["h"])][:,0].mean()));x=T[9];no={t["id"]:i+1 for i,t in enumerate(T)}
print("id",x["id"],"born frame",F.index(min(x["h"]))+1,"seen in",[F.index(f)+1 for f in sorted(x["seen"])],"back",[F.index(f)+1 for f in x["back"]])
last=max((f for f in x["seen"] if F.index(f)<30),default=max(x["seen"]));ref=S.K.touv(last,x["h"][last]);print("last seen before blink",F.index(last)+1)
own={}
for t in T:
    for f,k in t["seen"].items():own[f,k]=no[t["id"]]
for i,f in enumerate(F):
    if i<18:continue
    p=x["h"].get(f)
    if p is None:continue
    r=[]
    for k,q in enumerate(S.C[f]):
        Q=np.asarray(q["pts"],float);e,th,g=rt3.pair(rt.res(S.toxy(f,ref) if hasattr(S,"toxy") else S.K.toxy(f,ref),16),Q)
        r.append((abs(e)+30*abs(th)+g,k,e,th,g))
    r=sorted(r)[:2];hm=S.K.toxy(f,ref).mean(0)
    print("fr",i+1,"H %.0f"%S.H[f],"seen" if f in x["seen"] else "est ","estimate at",p.mean(0).round(),"| old place on lid now",hm.round(),"off by %.0f"%np.hypot(*(p.mean(0)-hm)),"| lines nearest OLD PLACE:",[("line%d across %.1f turn %.2f gap %.0f"%(k,e,th,g),"belongs to",own.get((f,k))) for _,k,e,th,g in r])
