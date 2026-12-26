"""Scores of the closing-clip test (PREREG_closing.json). Arms: L current linker, J joint tracer on one stretch, S shared identity. T1 first against second half; T2 before against after the blink;
T3 four stretches predict the fifth. Chance = curves shifted 8-20 px. Files: J<tile> (K = 1 run on that tile, its start trace J<tile>L is the current linker), SH1 / SH2 (shared, halves), SX<g> (shared without
stretch g). Built-in agreement: see the PREREG; suffix A = 6-number maps only.   usage: gc_closing.py t1 | t2 | t3 | t3img"""
from gc_metric import *
G="bacde"; NAME=dict(b="clip1_before",a="clip1_after",c="clip2",d="clip3",e="clip5")
def cur(t): return traces("K"+t)[0]
def rows(A,B):
    """points of A against the lash set B: list of (d, aligned, dark-clear flag)"""
    if not A or not B: return np.zeros((0,3))
    return np.concatenate([np.stack([r["d"],r["al"],r["res"]&(r["con"]>=16)],1) for r in score(A,[c["P"] for c in B])])
def sh(B,dx): return [dict(c,P=c["P"]+np.array(dx)) for c in B]
def line(nm,D):
    f=lambda d:"mean %5.2f median %4.2f cover %3.0f %%"%(d[:,0].mean(),np.median(d[:,0]),100*((d[:,0]<=3)&(d[:,1]>0)).mean()) if len(d) else "none"
    c=D[(D[:,0]<=3)&(D[:,1]>0)]; print(f"{nm:44s} ALL px {len(D):6d}: {f(D)}, matched part mean {c[:,0].mean():.2f} | dark clear ({100*D[:,2].mean():.0f} %): {f(D[D[:,2]>0])}",flush=True); return [float(D[:,0].mean()),float(np.median(D[:,0])),float(((D[:,0]<=3)&(D[:,1]>0)).mean())]
def both(pairs): return np.concatenate([np.concatenate([rows(a,b),rows(b,a)]) for a,b in pairs])
SHF=[(10,0),(-10,0),(16,0),(-16,0)]
if __name__=="__main__":
    w=sys.argv[1]; R={}
    if w=="t1":
        for nm,fa,fb in (("current linker, each stretch alone","J{g}1L","J{g}2L"),("joint tracer, each stretch alone","J{g}1_{g}1","J{g}2_{g}2"),("shared identity","SH1_{g}1","SH2_{g}2")):
            P={g:(cur(fa.format(g=g)),cur(fb.format(g=g))) for g in G}; R[nm]=line(nm,both(list(P.values()))); line("   chance (shifted)",np.concatenate([both([(a,sh(b,s)) for a,b in P.values()]) for s in SHF])); [line("   "+NAME[g],both([P[g]])) for g in G]; __import__("gc_online").arm(fa.replace("1","{h}")); print("   curves per half",{NAME[g]:(len(a),len(b)) for g,(a,b) in P.items()})
    if w=="t2":
        for x,l in (("","full maps"),("A","6-number maps")):
            for nm,f in (("current linker","J{g}"+x+"L"),("joint tracer","J{g}"+x+"_{g}"+x)): a,b=cur(f.format(g="b")),cur(f.format(g="a")); R[nm+x]=line(f"before / after blink, {nm}, {l}",both([(a,b)])); line("   chance (shifted)",np.concatenate([both([(a,sh(b,s))]) for s in SHF]))
    if w=="t3":
        D=[];X=[]
        for g in G:
            s=pickle.load(open(OUT+f"shared_KSX{g}.pkl","rb")); from gc_bezsearch import pts; pred=[dict(P=resample(pts(c))) for c in s["C"]]; own=cur(f"J{g}_{g}"); d=rows(own,pred); D.append(d); X.append(np.concatenate([rows(own,sh(pred,q)) for q in SHF])); line("predicted without it: "+NAME[g],d)
        R["t3"]=line("all five left out in turn",np.concatenate(D)); line("   chance (shifted)",np.concatenate(X))
    json.dump(R,open(OUT+f"closing_{w}.json","w"),indent=1)
