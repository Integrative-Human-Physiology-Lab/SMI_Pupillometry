"""Render an annotated QC video of a stimulus epoch: pupil boundary + center + live non-circularity
+ eye-motion readout, so a human can visually inspect detection quality frame-by-frame."""
import sys, glob, cv2, adi, numpy as np
AN=sys.argv[1]; SUB=sys.argv[2]; OFF=float(sys.argv[3]); COND=sys.argv[4]
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
src=open(AN+"/batch_all.py",encoding="utf-8").read().split("allrows=[]")[0]
ns={}; exec(src,ns)
det=ns['det']; contour=ns['contour']; valid=ns['valid']; SCALE=ns['SCALE']
folder=RAW+"/"+SUB; vid=ns['main_left'](folder); f=adi.read_file(glob.glob(folder+"/*.adicht")[0])
ri=max(range(f.n_records),key=lambda r:sum(1 for c in f.records[r].comments if any(k in c.text for k in ns['LABELS'])))
cms=[(float(c.time),c.text.strip()) for c in f.records[ri].comments]
i0=[i for i,(tt,x) in enumerate(cms) if x.strip()==COND][0]; tt=cms[i0][0]
st=next((t2 for t2,x2 in cms[i0+1:i0+9] if 'Start Stim' in x2),None); on=(st if st else tt+3)+OFF
cap=cv2.VideoCapture(vid); fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
f0=int((on-5)*fps); f1=int((on+12)*fps); cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,f0))
W=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
outp=AN+"/qc_raw_vs_fit/QC_%s_%s.mp4"%(SUB,COND.replace(' ',''))
vw=cv2.VideoWriter(outp,cv2.VideoWriter_fourcc(*'mp4v'),fps,(W,H))
lk=dict(winSize=(21,21),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,0.01))
prev=None;pts=None;age=0;fi=max(0,f0);DSF=0.5
while fi<f1:
    ok,fr=cap.read()
    if not ok: break
    g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); vis=fr.copy(); trel=fi/fps-on
    sm=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
    r=det.detect(sm); el=r.get('ellipse',{}); conf=r.get('confidence',0); nc=np.nan; mstep=np.nan
    if conf>=0.7:
        cx,cy=[c/SCALE for c in el['center']]; ax=[a/SCALE for a in el['axes']]; ang=el['angle']; Rp=max(ax)/2
        c,dark=contour(g,cx,cy,ax,ang)
        if c is not None and len(c)>=50 and valid(g,c,dark):
            cv2.drawContours(vis,[c],-1,(0,255,0),2); cv2.circle(vis,(int(cx),int(cy)),5,(0,0,255),-1)
            pts0=c.reshape(-1,2).astype(float); dx=pts0[:,0]-cx; dy=pts0[:,1]-cy
            rr=np.hypot(dx,dy); nc=100*np.std(rr)/np.mean(rr)
        # eye motion (half-res LK)
        s=cv2.resize(g,None,fx=DSF,fy=DSF)
        if prev is not None and pts is not None and len(pts)>5:
            nxt,stk,_=cv2.calcOpticalFlowPyrLK(prev,s,pts,None,**lk); good=stk.ravel()==1
            if good.sum()>5: mstep=float(np.median(np.hypot(*(nxt[good]-pts[good]).reshape(-1,2).T))/DSF); pts=nxt[good].reshape(-1,1,2); age+=1
            else: pts=None
        if pts is None or age>=10:
            m=np.zeros(s.shape,np.uint8); cv2.circle(m,(int(cx*DSF),int(cy*DSF)),int(Rp*2*DSF),255,-1); cv2.circle(m,(int(cx*DSF),int(cy*DSF)),int(Rp*1.15*DSF),0,-1)
            pts=cv2.goodFeaturesToTrack(s,80,0.01,4,mask=m); age=0
        prev=s
    col=(0,255,255)
    cv2.putText(vis,"%s  %s   t=%+.1fs from onset"%(SUB,COND,trel),(30,50),cv2.FONT_HERSHEY_SIMPLEX,1.1,col,2)
    cv2.putText(vis,"non-circularity: %s %%"%("%.1f"%nc if np.isfinite(nc) else "--"),(30,100),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,0),2)
    cv2.putText(vis,"eye motion: %s px/fr"%("%.1f"%mstep if np.isfinite(mstep) else "--"),(30,145),cv2.FONT_HERSHEY_SIMPLEX,1.0,(255,200,0),2)
    if trel>=0 and trel<0.15: pass
    if abs(trel)<0.5: cv2.putText(vis,"<<< ONSET",(W-350,50),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,0,255),3)
    vw.write(vis); fi+=1
cap.release(); vw.release()
print("saved",outp)
