"""Score 3D strand sets with THE METRIC on the held-out stacks. usage: gc_eval.py name=path.npz[:key] ... (projections at the f531 pose). Real side = traces of H1 and H2.
Also the reverse direction (model strand -> nearest traced curve) and the chance level (strands shifted along the lid)."""
from gc_metric import *
def model_px(p):
    p,_,k=p.partition("::"); z=np.load(p,allow_pickle=True); k=k or ("px_f531" if "px_f531" in z.files else "px"); return [np.asarray(q,float) for q in z[k]]
if __name__=="__main__":
    O={}
    for a in sys.argv[1:]:
        nm,p=a.split("=",1); px=model_px(p)
        for t in ("H1","H2"):
            ok,al=traces(t); R=score(ok,px); s=O[f"{nm} | {t}"]=summary(R); show(f"{nm} | {t}",s); Q=[summary(score(ok,shifted(px,dx))) for dx in (-85,-55,55,85)]; s=O[f"{nm} | {t} chance"]={k:(None if Q[0][k] is None else round(float(np.mean([q[k] for q in Q if q[k] is not None])),3)) for k in Q[0]}; show("   chance",s)
            R2=[q for q,c in zip(R,ok) if c["alpha"]>=.15]; s=O[f"{nm} | {t} lash-evidence"]=summary(R2); show("   lash evidence only",s)
            for th,f in dict(temporal=lambda x:x<DA.CX531_PIC-250,central=lambda x:abs(x-DA.CX531_PIC)<=250,nasal=lambda x:x>DA.CX531_PIC+250).items():
                r=[q for q,c in zip(R,ok) if f(c["P"][:,0].mean())]
                if r: s=O[f"{nm} | {t} {th}"]=summary(r); show("   "+th,s)
    fn=OUT+"eval_"+sys.argv[1].split("=")[0]+".json"; json.dump(O,open(fn,"w"),indent=1)
