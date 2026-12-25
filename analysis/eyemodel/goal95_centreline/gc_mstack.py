"""Multi-pose stacks. Select still runs: per 1.5 deg lid-angle bin up to 2 (longest, spread in time) from TRAIN blocks and 2 from HELD-OUT blocks. Blocks = 5 min (9000 decoded
frames); f531 is in block 5: odd blocks = train, even = held out (whole blocks, never interleaved frames). Sequential decode; each run is averaged onto its middle frame by an affine
ECC registration (lash band, smoothed 1.5 px). -> mstack.npz"""
from gc_common import *
import mc2_grab as G
R=json.load(open(OUT+"runs.json"))["runs"]; sel=[]
for a in np.arange(3,31.5,1.5):
    for held in (0,1):
        c=[r for r in R if a<=r["phi"]<a+1.5 and ((r["g0"]//9000)%2==0)==bool(held) and not(r["g0"]<48800 and r["g1"]>48600)]; c.sort(key=lambda r:-(r["g1"]-r["g0"])); got=[]
        for r in c:
            if all(abs(r["g0"]-q["g0"])>3000 for q in got): got.append(dict(r,held=held))
            if len(got)==2: break
        sel+=got
sel.sort(key=lambda r:r["g0"]); want={}
for i,r in enumerate(sel): m=(r["g0"]+r["g1"])//2; r["frames"]=list(range(max(r["g0"],m-10),min(r["g1"],m+10)+1)); [want.setdefault(g,i) for g in r["frames"]]
print("runs",len(sel),"frames",len(want),"train",sum(not r["held"] for r in sel)); buf={}; H=700; res={}
def finish(i):
    fr=sel[i]["frames"]; ims=[buf.pop(g) for g in fr if g in buf]; mid=len(ims)//2; ref=ims[mid]; s=lambda a:cv2.GaussianBlur(a[::1],(0,0),1.5)[:560:2,::2]; Rf=s(ref); b=DA.border531(); acc=np.zeros_like(ref); w=np.zeros_like(ref); cc=[]; sh=[]
    for a in ims:
        M=np.eye(2,3,dtype=np.float32)
        try: q,M=cv2.findTransformECC(Rf,s(a),M,cv2.MOTION_AFFINE,(3,60,1e-5),None,3)
        except cv2.error: continue
        M=M.copy(); M[:,2]*=2; o=cv2.warpAffine(a,M,(a.shape[1],a.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); acc+=o; w+=1; cc.append(q); sh.append(np.hypot(*(M@np.array([700,300,1])-[700,300])))
    sel[i].update(n=len(cc),ecc_min=float(min(cc)) if cc else 0,max_shift=float(max(sh)) if sh else 0); res[i]=(acc/np.maximum(w,1)).astype(np.float32); print(i,sel[i]["g0"],round(sel[i]["phi"],1),"held" if sel[i]["held"] else "train",sel[i]["n"],round(sel[i]["ecc_min"],3),round(sel[i]["max_shift"],2),flush=True)
for part in (0,1):
    cap=cv2.VideoCapture(G.PARTS[part]); f=0; off=part*G.N0; ws=[g for g in want if (g>=G.N0)==bool(part)]
    if not ws: continue
    while f<=max(ws)-off:
        if not cap.grab(): break
        g=f+off
        if g in want:
            ok,im=cap.retrieve(); im=im[:,:,1] if im.ndim==3 else im; buf[g]=DA.clean(im[:,G.OFF:G.OFF+G.W],g)[0][:H].astype(np.float32); i=want[g]
            if g==sel[i]["frames"][-1]: finish(i)
        f+=1
    cap.release()
k=sorted(res); np.savez_compressed(OUT+"mstack.npz",S=np.array([res[i] for i in k]),meta=json.dumps([sel[i] for i in k])); print("done",len(k))
