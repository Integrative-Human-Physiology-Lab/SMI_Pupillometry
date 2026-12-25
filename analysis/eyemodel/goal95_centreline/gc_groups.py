"""Same-height runs of the clip against each other: does the lash layout change at a point in time, or with lid height? median error (metric) for every pair of 11 runs + T; correlation of disagreement with
time gap and lid-height gap (permutation of run labels = Mantel test)."""
from gc_metric import *
L={r["g0"]:r for r in json.load(open(OUT+"cstack.json"))}; G=[48403,48452,48544,48612,48857,48905,49027,49306,49442,49511,49861]; A=[f"C{g}" for g in G]; A.insert(4,"T"); t=np.array([48682 if a=="T" else int(a[1:])+6 for a in A])/29.97; h=np.array([0. if a=="T" else L[int(a[1:])]["shift"][1] for a in A]); tr={a:traces(a) for a in A}; n=len(A); D=np.zeros((n,n))
for i in range(n):
    for j in range(n):
        if i!=j: D[i,j]=summary(score(tr[A[i]][0],[c["P"] for c in tr[A[j]][1] if not c["hug"]]))["err_all_median"]
D=(D+D.T)/2; print("       "+" ".join(f"{a[-5:]:>5s}" for a in A)); [print(f"{A[i][-5:]:>5s} "+" ".join("   - " if i==j else f"{D[i,j]:5.2f}" for j in range(n))+f"   t {t[i]-t[4]:+5.0f} s lid {h[i]:+5.1f}") for i in range(n)]
u=np.triu_indices(n,1); rk=lambda x:np.argsort(np.argsort(x)).astype(float); rs=np.random.default_rng(0)
for nm,q in (("time gap",t),("lid-height gap",h)):
    M=np.abs(q[:,None]-q[None]); c=np.corrcoef(rk(D[u]),rk(M[u]))[0,1]; nl=[]
    for _ in range(2000): p=rs.permutation(n); nl.append(np.corrcoef(rk(D[u]),rk(M[np.ix_(p,p)][u]))[0,1])
    print(f"disagreement vs {nm}: rank corr {c:+.2f}, permutation p {np.mean(np.array(nl)>=c):.3f}")
np.savez(OUT+"groups.npz",D=D,t=t,h=h,names=A)
