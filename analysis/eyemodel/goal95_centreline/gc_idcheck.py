"""LASH NUMBERS CHECKED WITHOUT THE CLUMP MAPS. One 6-number motion of the whole lash band between the middle frames of two stretches, found from a full search with rivals (gc_high.match) on raw pictures.
Every numbered line of the first stretch is carried over; does it land nearest to the line with the SAME number? Control: the same after moving it 8-20 px. Lines themselves were found on map-aligned stacks."""
from gc_high import *
J=json.load(open(OUT+"clump_lines.json")); VW={"clip1_before":(0,50006),"clip1_after":(0,50040),"clip2":(1,42616),"clip3":(2,42954),"clip5":(4,42716)}; H={n:hp(clean(raw(*cf))[0]) for n,cf in VW.items()}; W0=np.array([[1,0,0],[0,1,0]],float)
XY={n:{l["line"]:np.array(l["views"][n]["xy"]) for l in J["lines"] if l["views"][n]["id"] is not None} for n in VW}; ALLX={n:{l["line"]:np.array(l["views"][n]["xy"]) for l in J["lines"] if l["views"][n].get("xy")} for n in VW}; A={}; res={}
rng=np.random.default_rng(0); sh=[np.array([np.cos(a),np.sin(a)])*r for r in (8,14,20) for a in np.arange(8)*np.pi/4]
def test(P,n2,i,s=0):
    d={j:float(np.median(seg_dist(P+s,q)[0])) for j,q in ALLX[n2].items() if len(q)>1}; o=sorted(d,key=d.get); return o[0]==i,d[i],min(v for j,v in d.items() if j!=i)
T=[];C=[];per={}
for n2 in ("clip2","clip1_before","clip1_after","clip5"):
    b,r=match(H["clip3"],H[n2],BAND,(-150,150,-120,150),16); print(f"clip3 -> {n2}: shift {b[2].round(0)} score {b[0]:.3f} rival {r[0] if r else 0:.3f}",flush=True); A[n2]=b[1]; t=[]
    for i,P in XY["clip3"].items():
        if i==27 or i not in XY[n2] or len(P)<2: continue
        q=ap(b[1],P); a=test(q,n2,i); t.append(a[0]); C+=[test(q,n2,i,s)[0] for s in sh]; per.setdefault(i,{})[n2]=(a[0],round(a[1],1),round(a[2],1))
    print("   same number nearest:",sum(t),"of",len(t)); T+=t
print("all",sum(T),"of",len(T),f"| moved 8/14/20 px: {np.mean(np.array(C).reshape(-1,24)[:,:8]):.2f} {np.mean(np.array(C).reshape(-1,24)[:,8:16]):.2f} {np.mean(np.array(C).reshape(-1,24)[:,16:]):.2f}")
for i,p in sorted(per.items()): print(i,p)
pickle.dump(dict(A=A,per=per),open(OUT+"idcheck.pkl","wb"))
