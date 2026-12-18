import os, glob, subprocess, cv2, numpy as np, adi, csv, traceback
from scipy.io import wavfile
from pupil_detectors import Detector2D
RAW="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
OUT="C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/batch"
os.makedirs(OUT,exist_ok=True)
SCALE=0.25; GLINT=200; NANG=360; STEP=12
det=Detector2D(properties={"pupil_size_min":20,"pupil_size_max":250})
LABELS=['R Pupil','L Pupil','R Scratch','L Scratch','Deep Breath','R Nipple','L Nipple','Harp','Horn']

def main_left(folder):
    v=[f for f in glob.glob(folder+"/*.mp4") if os.path.basename(f).upper().startswith("LEFT")]
    if not v: v=glob.glob(folder+"/*.mp4")
    return max(v,key=os.path.getsize) if v else None

def cluster(ts,gap=2.0):
    out=[]
    for x in sorted(ts):
        if not out or x-out[-1]>gap: out.append(x)
    return np.array(out)

def align(vid,adpath):
    f=adi.read_file(adpath); names=[c.name for c in f.channels]
    if 'SYNC' not in names: return None
    si=names.index('SYNC')
    ri=max(range(f.n_records), key=lambda r: sum(1 for c in f.records[r].comments if any(k in c.text for k in LABELS)))
    sync=np.asarray(f.channels[si].get_data(ri+1),float); rng=sync.max()-sync.min()
    if rng<=0: return None
    thr=sync.min()+0.5*rng; se=np.where((sync[1:]>thr)&(sync[:-1]<=thr))[0]/1000.0
    wav=OUT+"/_a.wav"; subprocess.run(["ffmpeg","-y","-i",vid,"-map","0:a:0","-ac","1","-ar","1000",wav],capture_output=True)
    sr,a=wavfile.read(wav); a=a.astype(float); os.remove(wav)
    e=np.sqrt(np.convolve(a**2,np.ones(200)/200,'same')); et=e.mean()+3*e.std()
    ae=np.where((e[1:]>et)&(e[:-1]<=et))[0]/1000.0   # RAW edges — do NOT cluster (doublets are the discriminator)
    if len(se)<4 or len(ae)<4: return None
    viddur=len(a)/1000.0
    # The video covers only PART of a longer LabChart session, so se can extend past the video.
    # Pairwise-difference voting: candidate offset = ae_i - se_j (video=labchart+offset);
    # score = # distinct audio pulses matched. Robust to the video being a subset.
    diffs=np.unique(np.round(np.subtract.outer(ae,se).ravel(),1))
    scored=[]
    for cand in diffs:
        m=sum(1 for x in ae if np.min(np.abs(se+cand-x))<1.5)
        scored.append((m,cand))
    scored.sort(reverse=True)
    # keep top distinct candidate offsets (>=5 apart), each refined to matched-pair mean
    cands=[]
    for m,cand in scored:
        if m<4: break
        if all(abs(cand-c[0])>5 for c in cands):
            pairs=[(x,se[np.argmin(np.abs(se+cand-x))]) for x in ae if np.min(np.abs(se+cand-x))<1.5]
            off=float(np.mean([p[0]-p[1] for p in pairs])) if pairs else cand
            sl=1.0
            if len(pairs)>=3:
                av=np.array([p[0] for p in pairs]); sv=np.array([p[1] for p in pairs]); sl=float(np.polyfit(sv,av,1)[0])
            cands.append((off,m,sl))
        if len(cands)>=12: break
    if not cands: return None
    return dict(candidates=cands,nsync=len(se),record=ri,adi=f,viddur=viddur)

def choose_offset(al,t,size):
    """pick the sync candidate whose LIGHT (Pupil) epochs best match pupil CONSTRICTIONS."""
    f=al['adi']; cms=[(float(c.time),c.text.strip()) for c in f.records[al['record']].comments]; VD=al['viddur']
    # light epochs = Pupil-labeled marker -> next End Task
    light=[]
    for i,(tt,x) in enumerate(cms):
        if x.strip() in ('R Pupil','L Pupil'):
            et=next((t2 for t2,x2 in cms[i+1:i+9] if 'End Task' in x2),tt+45); light.append((tt,et))
    def lightcons(off):
        cons=[]
        for tt,et in light:
            a,b=tt+off,et+off
            if a<5 or b>VD: continue
            base=size[(t>=a-25)&(t<a-3)]; epo=size[(t>=a)&(t<b)]
            base=base[np.isfinite(base)]; epo=epo[np.isfinite(epo)]
            if len(base)>=3 and len(epo)>=3: cons.append(np.median(base)-np.median(epo))
        return float(np.mean(cons)) if cons else np.nan
    best=None;bkey=(-1,-1)
    for off,m,sl in al['candidates']:
        if abs(sl-1)>0.05 or m<5: continue
        instim=sum(1 for tt,x in cms if x.strip() in LABELS and 0<=tt+off<=VD)
        key=(instim,m)                        # maximize stimuli-in-video, then matched pulses
        if key>bkey: bkey=key;best=(off,m,sl,lightcons(off))
    return best

def contour(gray,cx,cy,ax,ang,dark_offset=25,glint_thresh=GLINT):
    Rr=max(ax)/2
    y0,y1=max(0,int(cy-Rr*0.3)),min(gray.shape[0],int(cy+Rr*0.3)); x0,x1=max(0,int(cx-Rr*0.3)),min(gray.shape[1],int(cx+Rr*0.3))
    inner=gray[y0:y1,x0:x1]; dark=int(np.median(inner)) if inner.size else 40
    pm=np.zeros(gray.shape,np.uint8); cv2.ellipse(pm,(int(cx),int(cy)),(int(ax[0]/2*1.05),int(ax[1]/2*1.05)),ang,0,360,255,-1)
    _,gl=cv2.threshold(gray,glint_thresh,255,cv2.THRESH_BINARY); gl=cv2.dilate(gl,np.ones((11,11),np.uint8))
    g2=gray.copy(); g2[cv2.bitwise_and(gl,pm)>0]=dark
    _,bw=cv2.threshold(g2,dark+dark_offset,255,cv2.THRESH_BINARY_INV)
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)); bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    cs,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); best=None;bd=1e9
    for c in cs:
        if cv2.contourArea(c)<np.pi*(0.4*Rr)**2: continue
        M=cv2.moments(c)
        if M['m00']<=0: continue
        d=np.hypot(M['m10']/M['m00']-cx,M['m01']/M['m00']-cy)
        if d<bd: best=c;bd=d
    return best,dark

def valid(gray,c,dark):
    a=cv2.contourArea(c); p=cv2.arcLength(c,True)
    if p==0 or a<=0: return False
    circ=4*np.pi*a/(p*p); sol=a/(cv2.contourArea(cv2.convexHull(c))+1e-9)
    m=np.zeros(gray.shape,np.uint8); cv2.drawContours(m,[c],-1,255,-1); mi=cv2.mean(gray,mask=m)[0]
    (_,_),(w,h),_=cv2.minAreaRect(c); ar=max(w,h)/(min(w,h)+1e-9)
    return circ>0.55 and sol>0.85 and mi<dark+35 and ar<1.8

def ransac(xs,ys,n=150,thr=10.):
    xs=np.asarray(xs,float);ys=np.asarray(ys,float);N=len(xs)
    if N<12: return None
    best=None;bc=0;rng=np.random.default_rng(0)
    for _ in range(n):
        idx=rng.choice(N,3,replace=False)
        try:co=np.polyfit(xs[idx],ys[idx],2)
        except Exception:continue
        inl=np.abs(np.polyval(co,xs)-ys)<thr
        if inl.sum()>bc:bc=inl.sum();best=inl
    if best is None or bc<max(12,0.25*N): return None
    return np.polyfit(xs[best],ys[best],2)

def lid(gray,cx,cy,Rr,up):
    H,W=gray.shape;xlo,xhi=int(max(0,cx-1.3*Rr)),int(min(W,cx+1.3*Rr))
    rlo,rhi=(0,int(cy-0.15*Rr)) if up else (int(cy+0.15*Rr),H)
    if rhi-rlo<10 or xhi-xlo<10: return None
    b=gray[rlo:rhi,xlo:xhi]
    if b.size==0: return None
    b=cv2.GaussianBlur(b,(5,5),0);s=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=5);xs=[];ys=[]
    for j in range(b.shape[1]):
        col=s[:,j] if up else -s[:,j];k=int(np.argmax(col))
        if col[k]>40:xs.append(xlo+j);ys.append(rlo+k)
    return ransac(xs,ys)

def extract(vid):
    cap=cv2.VideoCapture(vid);fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts=[];profs=[];i=0
    while True:
        if not cap.grab():break
        if i%STEP==0:
            ok,fr=cap.retrieve()
            if not ok:break
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
            sm=cv2.resize(g,None,fx=SCALE,fy=SCALE,interpolation=cv2.INTER_AREA)
            r=det.detect(sm);el=r.get('ellipse',{});conf=r.get('confidence',0)
            prof=np.full(NANG,np.nan,np.float32)
            if conf>=0.7:
                cx,cy=[c/SCALE for c in el['center']];ax=[a/SCALE for a in el['axes']];ang=el['angle'];Rr=max(ax)/2
                c,dark=contour(g,cx,cy,ax,ang)
                if c is not None and len(c)>=50 and valid(g,c,dark):
                    up=lid(g,cx,cy,Rr,True);lo=lid(g,cx,cy,Rr,False)
                    pts=c.reshape(-1,2).astype(float);dx=pts[:,0]-cx;dy=pts[:,1]-cy
                    ap=(np.degrees(np.arctan2(dy,dx))%360);rp=np.hypot(dx,dy)
                    occ=np.zeros(len(pts),bool)
                    if up is not None: occ|=pts[:,1]<np.polyval(up,pts[:,0])
                    if lo is not None: occ|=pts[:,1]>np.polyval(lo,pts[:,0])
                    bid=np.floor(ap).astype(int)%NANG
                    for b in range(NANG):
                        sel=(bid==b)&(~occ)
                        if sel.any(): prof[b]=np.median(rp[sel])
            ts.append(i/fps);profs.append(prof)
        i+=1
    cap.release()
    return np.array(ts),np.array(profs)

def per_condition(t,R,al):
    f=al['adi']; cms=[(float(c.time),c.text.strip()) for c in f.records[al['record']].comments]; OFFS=al['offset']; VD=al.get('viddur',1e9)
    def nextk(i,key): return next((t2 for t2,x2 in cms[i+1:i+9] if key in x2),None)
    out=[]
    for i,(tt,x) in enumerate(cms):
        if x.strip() in LABELS:
            et=nextk(i,'End Task') or tt+60; st=nextk(i,'Start Stim'); sp=nextk(i,'Stop Stim')
            s0=(st if st else tt+3); s1=(sp if sp else et)
            if (tt+OFFS-30)<0 or (s1+OFFS)>VD:   # stimulus window outside the video -> not captured
                out.append((x.strip(),0,0,float('nan'),float('nan'),float('nan'))); continue
            def win(va,vb):
                sel=(t>=va)&(t<vb)
                if sel.sum()<4: return None,0
                sub=R[sel]; ps=np.nanmean(sub,1); med=np.nanmedian(ps); mad=np.nanmedian(np.abs(ps-med))*1.4826+1e-6
                keep=np.abs(ps-med)<2.5*mad; sub=sub[keep]
                if len(sub)<4: return None,0
                return np.nanmean(sub,0),len(sub)
            rest,nr=win(tt+OFFS-30,tt+OFFS-5); stim,ns=win(s0+OFFS,s1+OFFS)
            if rest is None or stim is None: out.append((x.strip(),nr,ns,float('nan'),float('nan'),float('nan'))); continue
            diff=stim-rest; ds=float(np.nanmean(diff)); loc=diff-np.nanmean(diff); lrms=float(np.sqrt(np.nanmean(loc**2)))
            L=np.nanmean(loc[135:226]); Rr2=np.nanmean(np.concatenate([loc[315:],loc[:46]]))
            out.append((x.strip(),nr,ns,ds,lrms,float(L-Rr2)))
    return out

allrows=[]
for folder in sorted(glob.glob(RAW+"/*")):
    if not os.path.isdir(folder): continue
    name=os.path.basename(folder); vid=main_left(folder); ad=glob.glob(folder+"/*.adicht")
    if not vid or not ad:
        print("["+name+"] skip (no video/adicht)",flush=True); continue
    try:
        print("["+name+"] aligning (candidates)...",flush=True)
        al=align(vid,max(ad,key=os.path.getsize))
        if al is None: print("["+name+"] alignment failed",flush=True); continue
        print("["+name+"] extracting...",flush=True)
        t,R=extract(vid); size=np.nanmean(R,1)
        ch=choose_offset(al,t,size)
        if ch is None: print("["+name+"] no valid offset survived light-reflex check",flush=True); continue
        al['offset']=ch[0]; nmatch=ch[1]; slope=ch[2]
        aq="OK" if (nmatch>=5 and abs(slope-1)<0.03) else "WEAK"
        print("["+name+"] offset=%.1fs match=%d/%d slope=%.3f [%s]"%(al['offset'],nmatch,al['nsync'],slope,aq),flush=True)
        nvalid=int(np.sum(~np.all(np.isnan(R),1)))
        pc=per_condition(t,R,al)
        np.savez_compressed(OUT+"/"+name+"_LEFT.npz",t=t,R=R,offset=al['offset'],aq=aq)
        for row in pc: allrows.append((name,aq)+row)
        print("["+name+"] done (%d valid frames)"%nvalid,flush=True)
    except Exception as ex:
        print("["+name+"] ERROR "+str(ex),flush=True); traceback.print_exc()

with open(OUT+"/all_conditions.csv","w",newline="") as fo:
    w=csv.writer(fo); w.writerow(["participant","align_q","condition","n_rest","n_stim","dSize","localRMS","LRasym"])
    for r in allrows: w.writerow([r[0],r[1],r[2],r[3],r[4],"%.1f"%r[5],"%.2f"%r[6],"%.2f"%r[7]])
print("\nALL DONE. %d rows -> %s/all_conditions.csv"%(len(allrows),OUT),flush=True)
