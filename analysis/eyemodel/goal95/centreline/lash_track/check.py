from link import *
D,v=pickle.load(open("final.pkl","rb"));H=json.load(open("../../physics/data/partly.json"));K=["K1","K2","K3","N4","N5"]
for c,f in((0,50009),(0,50041),(1,42616),(2,42955)):
    m=Map(*D[c][f]);h=H[str(f)];o2=np.array([235-BX,-BY]);d=lambda a,b:np.median(np.linalg.norm(a[:,None]-b[None],axis=2).min(1));hl={k:np.array(even(np.array(h[k],float)+o2,60)) for k in K if k in h}
    for i,k in enumerate(K):
        p=m(np.array(even(np.array(S[f"0|50009|{i+1}"])-o,30)));r={q:d(p,l) for q,l in hl.items()};n=min(r,key=r.get);print(f,k,"own %.1f px"%r[k] if k in r else "no hand line","nearest",n,"%.1f"%r[n])
