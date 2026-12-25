"""At the SAME lid height, does agreement with T depend on time, gaze or registration? C stacks of the clip + H1 / H2. Rank correlations; H1 / H2 are only listed (already scored, nothing is chosen from this)."""
from gc_metric import *
L=json.load(open(OUT+"cstack.json")); R={r["g0"]:r for r in json.load(open(OUT+"runs.json"))["runs"]}; T0=48682; p0=min(R.values(),key=lambda r:abs(r["g0"]-48669))["pupil"]; ref=traces("T")[0]; rows=[]
for r in L:
    s=summary(score(ref,[c["P"] for c in traces(f"C{r['g0']}")[1] if not c["hug"]])); rows.append([abs(r["shift"][1]),abs(r["g0"]+6-T0)/29.97,np.hypot(*(np.array(R[r["g0"]]["pupil"])-p0)),r["ncc"],s["err_all_median"],s["COV3"]])
a=np.array(rows); near=a[:,0]<=12; rk=lambda x:np.argsort(np.argsort(x)).astype(float); print("pupil at T",p0,"| runs within 12 px of f531 lid height:",near.sum())
for r,k in zip(np.array(L)[near],a[near]): print(r["g0"],f"lid {k[0]:.1f} px, {k[1]:.0f} s away, pupil centre {k[2]:.0f} px away, ncc {k[3]:.2f}, median {k[4]:.2f}, cov {100*k[5]:.0f} %")
for nm,m in (("all runs",near|True),("within 12 px",near)): print(nm,"rank corr of coverage with: lid",f"{np.corrcoef(rk(a[m,0]),rk(a[m,5]))[0,1]:+.2f}","time",f"{np.corrcoef(rk(a[m,1]),rk(a[m,5]))[0,1]:+.2f}","pupil position",f"{np.corrcoef(rk(a[m,2]),rk(a[m,5]))[0,1]:+.2f}","n",m.sum())
