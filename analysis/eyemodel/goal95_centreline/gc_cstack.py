"""Independent stacks at NEARLY THE SAME lid pose: every still run of the exempt f531 clip (48095-50060) that has no frame in 48640-48740 (T, H1, H2 and what lies between them).
Each frame is registered onto the T stack by the smooth 150 px warp of gc_stack.py (it cannot move one lash against its neighbour), started from a coarse template shift.
-> stack_C<g0>.npz in f531 coordinates; cstack.json (shift, ncc, frames). Real frames: local only."""
from gc_common import *
import mc2_grab as G
R_=[r for r in json.load(open(OUT+"runs.json"))["runs"] if r["g0"]>=48095 and r["g1"]<=50060 and (r["g1"]<48640 or r["g0"]>48740) and abs(r["phi"]-23.35)<=4]
for r in R_: m=(r["g0"]+r["g1"])//2; r["frames"]=[g for g in range(max(r["g0"],m-6),min(r["g1"],m+6)+1)]
want={g for r in R_ for g in r["frames"]}; print("runs",len(R_),"frames",len(want),flush=True); buf={}
for part in (0,1):
    off=part*G.N0; ws=[g for g in want if (g>=G.N0)==bool(part)]
    if not ws: continue
    cap=cv2.VideoCapture(G.PARTS[part]); f=0
    while f<=max(ws)-off:
        if not cap.grab(): break
        if f+off in want: ok,im=cap.retrieve(); im=im[:,:,1] if im.ndim==3 else im; buf[f+off]=im[:,G.OFF:G.OFF+G.W].copy()
        f+=1
    cap.release()
print("decoded",len(buf),flush=True); s=open(os.path.join(HERE,"gc_stack.py")).read(); exec(s[:s.index("def build(")])      # register(), spk(), band, samp() exactly as used for T / H1 / H2 (acquires the GPU slot)
z=np.load(OUT+"stack_T.npz"); Tm=z["mean"]; RT=torch.as_tensor(Tm,device=dev); RmT=torch.as_tensor((band&(z["n"]>=len(C.SPLIT["T"])*.6)).astype(np.float32),device=dev)
hp=lambda a:(lambda l:l-cv2.GaussianBlur(l,(0,0),12))(cv2.GaussianBlur(np.log(np.clip(a,8,None)),(0,0),2.)).astype(np.float32); Th=hp(Tm); ys,xs=np.where(band); y0,y1,xa,xb=ys.min(),ys.max(),100,1350; out=[]
for r in R_:
    a0,_=DA.clean(buf[r["frames"][len(r["frames"])//2]],r["frames"][0]); A=np.pad(hp(a0),((150,150),(60,60))); q=cv2.matchTemplate(A[150+y0-100:150+y1+100,60+xa-50:60+xb+50],Th[y0:y1,xa:xb],cv2.TM_CCORR_NORMED,mask=band[y0:y1,xa:xb].astype(np.float32)); q=np.nan_to_num(q,posinf=0,neginf=0); _,v,_,p=cv2.minMaxLoc(q); dx,dy=p[0]-50,p[1]-100
    P=torch.zeros(2,gh,gw,device=dev); P[0]+=dx; P[1]+=dy; S,V,nc=[],[],[]
    for g in r["frames"]:
        im,bd=DA.clean(buf[g],g); o,vv,P,n,d=register(im.astype(np.float32),bd,RT,RmT,P); S.append(o*np.median(Tm[band&vv])/np.median(o[band&vv])); V.append(vv); nc.append(n)
    S,V=np.array(S,np.float32),np.array(V); n=V.sum(0); w=V/np.maximum(n,1); mean=np.where(n>0,(S*w).sum(0),S.mean(0)); hpb=lambda a:a-cv2.GaussianBlur(a,(0,0),8); ms=(RmT.cpu().numpy()>0)&(n>0); cc=float(np.corrcoef(hpb(mean)[ms],hpb(Tm)[ms])[0,1]); rec=dict(g0=r["g0"],n=len(S),phi=r["phi"],coarse=[int(dx),int(dy)],coarse_ncc=float(v),shift=[float(np.median(d[k][band])) for k in (0,1)],range=[float(np.percentile(d[1][band],95)-np.percentile(d[1][band],5))],ncc=cc)
    np.savez_compressed(OUT+f"stack_C{r['g0']}.npz",mean=mean.astype(np.float32),n=n,frames=r["frames"]); out.append(rec); print(rec,flush=True); json.dump(out,open(OUT+"cstack.json","w"),indent=1); mc2_gpu.between()
for h in ("H1","H2"): b_=np.load(OUT+f"stack_{h}.npz"); ms=(RmT.cpu().numpy()>0)&(b_["n"]>0); hpb=lambda a:a-cv2.GaussianBlur(a,(0,0),8); print("for reference, ncc of",h,"with T:",round(float(np.corrcoef(hpb(b_["mean"])[ms],hpb(Tm)[ms])[0,1]),3))
