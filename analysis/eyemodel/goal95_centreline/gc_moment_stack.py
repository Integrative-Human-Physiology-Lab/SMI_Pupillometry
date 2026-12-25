"""Matched stacks for 'do lashes resettle between moments?': 5 long still runs of the exempt clip at similar lid height, first 12 and last 12 frames of each = halves a / b (12 frames, disjoint).
 stack_Cr<g0>a/b : every frame registered to T (smooth 150 px warp, as all stacks)      stack_Cd<g0>a : half a registered DIRECTLY onto run 49626 half a (no detour over T)"""
from gc_common import *
import mc2_grab as G
RUNS=[49442,49531,49570,49626,49885]; REFR=49626; rr={r["g0"]:r for r in json.load(open(OUT+"runs.json"))["runs"]}; fr={}
for g in RUNS: r=rr[g]; n=r["g1"]-r["g0"]+1; assert n>=24 and r["g0"]>48740 and r["g1"]<=50060; fr[g,"a"]=list(range(r["g0"],r["g0"]+12)); fr[g,"b"]=list(range(r["g1"]-11,r["g1"]+1)); print(g,"run length",n,"gap between halves",n-24)
want={g for v in fr.values() for g in v}; buf={}
for part in (0,1):
    off=part*G.N0; ws=[g for g in want if (g>=G.N0)==bool(part)]
    if not ws: continue
    cap=cv2.VideoCapture(G.PARTS[part]); f=0
    while f<=max(ws)-off:
        if not cap.grab(): break
        if f+off in want: ok,im=cap.retrieve(); im=im[:,:,1] if im.ndim==3 else im; buf[f+off]=im[:,G.OFF:G.OFF+G.W].copy()
        f+=1
    cap.release()
s=open(os.path.join(HERE,"gc_stack.py")).read(); exec(s[:s.index("def build(")]); z=np.load(OUT+"stack_T.npz"); cs={r["g0"]:r for r in json.load(open(OUT+"cstack.json"))}
def stack(gs,Rm_,ok,P,name):
    RT=torch.as_tensor(Rm_,device=dev); M=torch.as_tensor(ok.astype(np.float32),device=dev); S,V,nc=[],[],[]
    for g in gs:
        im,bd=DA.clean(buf[g],g); o,v,P,n,d=register(im.astype(np.float32),bd,RT,M,P); S.append(o*np.median(Rm_[ok&v])/np.median(o[ok&v])); V.append(v); nc.append(n)
    S,V=np.array(S,np.float32),np.array(V); n=V.sum(0); m=np.where(n>0,(S*(V/np.maximum(n,1))).sum(0),S.mean(0)).astype(np.float32); np.savez_compressed(OUT+f"stack_{name}.npz",mean=m,n=n,frames=gs); print(name,"ncc",round(float(np.mean(nc)),3),flush=True); return m,n,P
okT=band&(z["n"]>=7); PP={}
for (g,h),gs in fr.items():
    P=torch.zeros(2,gh,gw,device=dev); P[0]+=cs[g]["coarse"][0]; P[1]+=cs[g]["coarse"][1]; m,n,PP[g,h]=stack(gs,z["mean"],okT,P,f"Cr{g}{h}"); mc2_gpu.between()
zr=np.load(OUT+f"stack_Cr{REFR}a.npz")
for g in RUNS:
    if g!=REFR: stack(fr[g,"a"],zr["mean"],band&(zr["n"]>=7),PP[g,"a"],f"Cd{g}a"); mc2_gpu.between()
print("ALL DONE")
