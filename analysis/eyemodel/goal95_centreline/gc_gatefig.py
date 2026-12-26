"""Gate 1 picture: one crop per layout: image | known lashes | current tracer | joint tracer. usage: gc_gatefig.py <suffix> S3 S4 S5"""
from gc_metric import *
from gc_floor_runs import visruns
suf=sys.argv[1]; F=[]; col=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80),(160,160,255),(120,255,200)]
for t in sys.argv[2:]:
    z=np.load(OUT+f"synth_{t}.npz"); I=z["I"]; vis=[r for q,v in zip(z["px"],z["vis"]) for r in visruns(q,v,z["mask"])]; den=cv2.boxFilter(cv2.polylines(np.zeros(I.shape,np.float32),[np.round(v).astype(np.int32) for v in vis],False,1.,1),-1,(240,150)); med=np.argsort(np.abs(den[100:-100,140:-140]-np.percentile(den[100:-100,140:-140],85)),axis=None)[0]; cy,cx=np.unravel_index(med,den[100:-100,140:-140].shape); x0,y0=cx+140-120,cy+100-75      # crop chosen by crowding only (85th percentile), not by result
    b=cv2.resize(cv2.cvtColor(np.clip((I[y0:y0+150,x0:x0+240]-20)*1.6,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC); row=[b]
    for nm,C in (("known lashes",vis),("current tracer",[c["P"] for c in traces(t)[0]]),("joint tracer",[c["P"] for c in traces("B"+t+suf)[0]])):
        im=b.copy()
        for k,q in enumerate(C): cv2.polylines(im,[np.round((np.asarray(q)-[x0,y0]+.5)*3*16).astype(np.int32)],False,col[k%8],1,cv2.LINE_AA,4)
        cv2.putText(im,f"{t} {nm}",(8,22),0,.6,(255,255,255),1,cv2.LINE_AA); row.append(im)
    F.append(np.vstack([np.hstack(row[:2]),np.hstack(row[2:])]))
cv2.imwrite(OUT+"REVIEW/gate1.png",np.vstack(F))
